// Qwen3-ASR-1.7B on the ANE, copied from ios-probe/Sources/Probe.swift (Core ML encoder, 4-chunk Core AI decoder,
// 4-bit + int8 down_proj, host-owned KV).
import CoreAI
import CoreML
import Foundation

let D = 2048, CAP = 512, NC = 4, T = 64, HP = 4, NKV = 8, HD = 128
let NEG = Float16(-30000)
let INV: [Double] = (0..<(HD / 2)).map { pow(1e6, -Double(2 * $0) / Double(HD)) }

final class Decoder {
    var keep: [Any] = []
    var body: [FnBinding] = [], head64: FnBinding, head1: FnBinding
    let x0: Buf, cos: Buf, sin: Buf, mask: Buf, yLast: Buf, hx1: Buf
    var lg64: [Buf] = [], lg1: [Buf] = []
    var hist: [(Buf, Buf)] = []          // (history, new rows) per chunk / layer / k|v
    var callMs: [Double] = []

    init(dir: URL, gpu: Bool) async throws {
        var chunks: [Fn] = []
        for c in 0..<NC { let m = try await loadModel(dir.appendingPathComponent("chunk\(c).aimodel"), gpu: gpu); keep.append(m); chunks.append(try Fn(m, "p64")) }
        let hm = try await loadModel(dir.appendingPathComponent("head.aimodel"), gpu: gpu); keep.append(hm)
        let h64 = try Fn(hm, "v64"), h1 = try Fn(hm, "v1")
        let f0 = chunks[0]
        x0 = try f0.buf("x"); cos = try f0.buf("cos"); sin = try f0.buf("sin"); mask = try f0.buf("mask")
        let NL = f0.inputNames.filter { $0.hasPrefix("k") }.count
        var x = x0
        for c in 0..<NC {
            let f = chunks[c]
            let y = c + 1 < NC ? try chunks[c + 1].buf("x") : try h64.buf("x")
            var ins: [String: Buf] = ["x": x, "cos": cos, "sin": sin, "mask": mask], outs: [String: Buf] = ["y": y]
            for a in ["k", "v"] { for j in 0..<NL {
                let h = try f.buf("\(a)\(j)"), n = try f.buf("\(a)n\(j)"); ins["\(a)\(j)"] = h; outs["\(a)n\(j)"] = n; hist.append((h, n))
            } }
            body.append(try FnBinding(f, ins, outs)); x = y
        }
        yLast = x
        lg64 = try (0..<HP).map { try h64.buf("l\($0)") }
        head64 = try FnBinding(h64, ["x": yLast], Dictionary(uniqueKeysWithValues: lg64.enumerated().map { ("l\($0.offset)", $0.element) }))
        hx1 = try h1.buf("x"); lg1 = try (0..<HP).map { try h1.buf("l\($0)") }
        head1 = try FnBinding(h1, ["x": hx1], Dictionary(uniqueKeysWithValues: lg1.enumerated().map { ("l\($0.offset)", $0.element) }))
        keep.append(contentsOf: chunks)
    }

    /// rows: n embedding rows (D fp16 each) starting at `rows`; positions start..<start+n.
    func step(_ rows: UnsafePointer<Float16>, start: Int, n: Int, head: Bool) async throws {
        let xs = x0.strides
        memset(x0.p, 0, x0.count * 2)
        for t in 0..<n { for d in 0..<D { x0.p[d * xs[1] + t * xs[3]] = rows[t * D + d] } }
        let cs = cos.strides[0]
        for t in 0..<T { for j in 0..<(HD / 2) {
            let a = Double(start + t) * INV[j]; let c = Float16(Foundation.cos(a)), s = Float16(Foundation.sin(a))
            cos.p[t * cs + j] = c; cos.p[t * cs + j + HD / 2] = c; sin.p[t * cs + j] = s; sin.p[t * cs + j + HD / 2] = s
        } }
        let ms = mask.strides[0]
        for t in 0..<T {
            let r = mask.p + t * ms
            for i in 0..<(CAP + T) { r[i] = NEG }
            for i in 0..<start { r[i] = 0 }
            for i in 0...t { r[CAP + i] = 0 }
        }
        for b in body + (head ? [head64] : []) { let t0 = nowMs(); try await b.run(); callMs.append(nowMs() - t0) }
        let w = min(n, CAP - start)
        for (h, nw) in hist {   // (NKV, CAP, HD) <- (NKV, T, HD)
            for k in 0..<NKV { memcpy(h.p + k * h.strides[0] + start * h.strides[1], nw.p + k * nw.strides[0], w * HD * 2) }
        }
    }

    func amax(_ parts: [Buf], _ t: Int) -> Int {
        var best = -Float.infinity, bi = 0
        for (i, b) in parts.enumerated() {
            let vp = b.shape[1], st = b.strides[1]
            for v in 0..<vp { let x = Float(b.p[v * st + t]); if x > best { best = x; bi = i * vp + v } }
        }
        return bi
    }

    /// Greedy decoding. `draft` is a guess at the answer (the previous partial result): its tokens are checked up to 64
    /// per call, so re-recognising a growing sentence only pays for what changed. The output is the same as without it.
    /// With `topK` > 0 it also returns one `TokenStat` per token.
    func generate(_ emb: [Float16], E: UnsafePointer<Float16>, eos: Set<Int>, maxNew: Int, draft: [Int] = [], topK: Int = 0) async throws -> (ids: [Int], stats: [TokenStat]) {
        let N = emb.count / D
        let e = UnsafeMutablePointer<Float16>.allocate(capacity: max(emb.count, T * D)); e.initialize(repeating: 0, count: max(emb.count, T * D))
        defer { e.deallocate() }
        emb.withUnsafeBufferPointer { e.update(from: $0.baseAddress!, count: emb.count) }
        var n = 0, s0 = 0
        while s0 < N { n = min(T, N - s0); try await step(e + s0 * D, start: s0, n: n, head: false); s0 += T }
        for d in 0..<D { hx1.p[d * hx1.strides[1]] = yLast.p[d * yLast.strides[1] + (n - 1)] }
        try await head1.run()
        var stats: [TokenStat] = [], pending: TokenStat?     // pending: belongs to nxt, which is not in `out` yet
        func pick(_ parts: [Buf], _ t: Int) -> Int {
            guard topK > 0 else { return amax(parts, t) }
            let r = topTokens(parts, t, k: topK); pending = r.stat
            return r.id
        }
        var nxt = pick(lg1, 0), out: [Int] = [], drafting = true
        let limit = min(maxNew, CAP - N - T)
        while !eos.contains(nxt) && out.count < limit {
            var batch = [nxt]
            drafting = drafting && out.count < draft.count && draft[out.count] == nxt
            if drafting { batch += draft[(out.count + 1)..<min(draft.count, out.count + T, limit)] }
            for (i, id) in batch.enumerated() { (e + i * D).update(from: E + id * D, count: D) }
            try await step(e, start: N + out.count, n: batch.count, head: true)
            for i in 0..<batch.count {
                out.append(batch[i]); if let s = pending { stats.append(s) }
                nxt = pick(lg64, i)
                if i + 1 < batch.count, nxt != batch[i + 1] { break }
            }
        }
        return (out, stats)
    }
}

// MARK: encoder --------------------------------------------------------------------------------------------------

final class Encoder {
    let model: MLModel
    init(url: URL, gpu: Bool) throws {
        let cfg = MLModelConfiguration(); cfg.computeUnits = gpu ? .cpuAndGPU : .cpuAndNeuralEngine
        model = try MLModel(contentsOf: url, configuration: cfg)
    }
    /// One 8 s window: mel (128 x 800 fp16) -> the first `valid` rows of (104, D).
    func run(mel: Data, valid: Int) throws -> [Float16] {
        let x = try MLMultiArray(shape: [1, 128, 800], dataType: .float16)
        mel.withUnsafeBytes { src in x.withUnsafeMutableBytes { dst, _ in dst.copyMemory(from: src) } }
        let km = try MLMultiArray(shape: [1, 1, 1, 104], dataType: .float16)
        km.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in for i in 0..<104 { p[i] = i < valid ? 0 : NEG } }
        let o = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["mel": x, "km": km]))
        guard let e = o.featureValue(for: "emb")?.multiArrayValue else { throw ProbeError("encoder: no emb") }
        let st = e.strides.map { $0.intValue }
        var rows = [Float16](repeating: 0, count: valid * D)
        e.withUnsafeBufferPointer(ofType: Float16.self) { p in
            for r in 0..<valid { for d in 0..<D { rows[r * D + d] = p[r * st[1] + d * st[2]] } }
        }
        return rows
    }
}

