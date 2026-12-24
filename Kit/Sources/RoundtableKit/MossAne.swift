// MOSS on the Neural Engine, from ios-moss: Whisper encoder in Core ML (distilled 8 / 20 s windows, the original for 30 s) and
// the Qwen3-0.6B decoder in Core AI (int8, KV cache of 1024 / 2048 tokens owned by us, one copy of the weights). The KV size limits
// prompt + answer, about 27 tokens per second of audio.
import CoreAI
import CoreML
import Foundation

private let width = 1024

/// The embedding table in int8, mapped from the file: 151936 rows, then one scale per row.
private struct Embedding {
    let rows: UnsafePointer<Int8>, scale: UnsafePointer<Float>
    init(_ url: URL) throws {
        let n = 151936, size = n * width + n * 4, fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw RoundtableError("Cannot read the embedding table") }
        defer { close(fd) }
        guard lseek(fd, 0, SEEK_END) == size, let m = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), m != MAP_FAILED else { throw RoundtableError("Cannot read the embedding table") }
        rows = UnsafePointer(m.assumingMemoryBound(to: Int8.self)); scale = UnsafePointer((m + n * width).assumingMemoryBound(to: Float.self))
    }
    func read(_ id: Int, to p: UnsafeMutablePointer<Float16>) {
        let r = rows + id * width, s = scale[id]
        for d in 0..<width { p[d] = Float16(Float(r[d]) * s) }
    }
}

final class MossAne {
    var cap: Int { decoder.cap }
    private let encoder: AneMossEncoder, decoder: AneMossDecoder, table: Embedding

    /// `directory` holds enc.mlmodelc, enc_win.mlmodelc, cai_i8_shared/ and embed.i8.
    init(directory: URL) async throws {
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 1)
        table = try Embedding(directory.appendingPathComponent("embed.i8"))
        encoder = try AneMossEncoder(root: directory)
        let dir = directory.appendingPathComponent("cai_i8_shared")
        do { decoder = try await AneMossDecoder(dir: dir) } catch {
            // A stale Core AI compile cache (after a reinstall) fails the load: clear this app's own cache and recompile.
            #if os(iOS)
            for d in [FileManager.SearchPathDirectory.cachesDirectory, .applicationSupportDirectory] {
                if let u = FileManager.default.urls(for: d, in: .userDomainMask).first { try? FileManager.default.removeItem(at: u.appendingPathComponent("coreai-cache")) }
            }
            decoder = try await AneMossDecoder(dir: dir)
            #else
            throw error
            #endif
        }
    }

    /// Before and after one line on its own, which fits the small cache: if the window is in the big one, that stays as it is.
    func setAside() -> Bool { decoder.setAside() }
    func bringBack() -> Bool { decoder.bringBack() }

    func encode(mel: [Float], frames: Int, valid: Int) throws -> [Float16] { try encoder.run(mel: mel, frames: frames, valid: valid) }

    /// `ids` (audio rows at `pos`) and `prefix`, the part of the answer that is kept, make the prompt; its first `reuse` rows are still
    /// in the KV cache. Returns the whole answer.
    func generate(_ ids: [Int], audio: [Float16], at pos: [Int], prefix: [Int], reuse: Int, draft: [Int], eos: Set<Int>, stop: ([Int], Int) -> Bool) async throws -> (ids: [Int], calls: Int, ended: Bool) {
        let all = ids + prefix, p = UnsafeMutablePointer<Float16>.allocate(capacity: all.count * width); defer { p.deallocate() }
        for (i, id) in all.enumerated() { table.read(id, to: p + i * width) }
        audio.withUnsafeBufferPointer { a in for (k, i) in pos.enumerated() { (p + i * width).update(from: a.baseAddress! + k * width, count: width) } }
        return try await decoder.generate(p, n: all.count, reuse: reuse, table: table, prefix: prefix, draft: draft, eos: eos, stop: stop)
    }
}

/// Only the window in use is held (each loaded window has its own copy of the weights on the Neural Engine, about 0.5 GB); a switch
/// takes 40 to 70 ms. The first load of a window after an install compiles it (over 10 s on an iPhone), so all are loaded once at the start.
private final class AneMossEncoder {
    private var held: (window: Int, model: MLModel)?
    private let root: URL
    init(root: URL) throws {
        self.root = root
        for w in [30, 20] { _ = try autoreleasepool { try load(w) } }
        held = (8, try load(8))
    }
    private func load(_ w: Int) throws -> MLModel {
        let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
        if w != 30 { cfg.functionName = "w\(w)" }
        return try MLModel(contentsOf: root.appendingPathComponent(w == 30 ? "enc.mlmodelc" : "enc_win.mlmodelc"), configuration: cfg)
    }
    func run(mel: [Float], frames: Int, valid: Int) throws -> [Float16] {
        let w = [8, 20, 30].first { Double($0) * 12.5 >= Double(valid) } ?? 30
        if held?.window != w { autoreleasepool { held = nil }; held = (w, try autoreleasepool { try load(w) }) }
        return try autoreleasepool {
            let F = 100 * w, x = try MLMultiArray(shape: [1, 80, NSNumber(value: F)], dataType: .float16)
            x.withUnsafeMutableBytes { dst, st in
                let d = dst.bindMemory(to: Float16.self)
                for c in 0..<80 { for f in 0..<F { d[c * st[1] + f * st[2]] = Float16(mel[c * frames + f]) } }
            }
            let o = try held!.model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["mel": x]))
            guard let e = o.featureValue(for: "emb")?.multiArrayValue else { throw RoundtableError("MOSS encoder: no output") }
            let st = e.strides.map(\.intValue)
            var rows = [Float16](repeating: 0, count: valid * width)
            e.withUnsafeBufferPointer(ofType: Float16.self) { p in for r in 0..<valid { for d in 0..<width { rows[r * width + d] = p[r * st[1] + d * st[2]] } } }
            return rows
        }
    }
}

private final class AneMossDecoder {
    private final class Entry { var x: Buf!, cos: Buf!, sin: Buf!, mask: Buf!, y: Buf!; var news: [Buf] = [], logits: [Buf]?, body: [FnBinding] = [], full: [FnBinding] = [] }
    private final class Cache { let cap: Int; var hist: [Buf] = [], entries: [Int: Entry] = [:], sizes: [Int] = [], verify: [Int] = []; init(_ c: Int) { cap = c } }
    private let NC = 4, HP = 4, heads = 8, far = Float16(-30000)
    private let freq: [Double] = (0..<(HD / 2)).map { pow(1e6, -Double(2 * $0) / Double(HD)) }
    private var keep: [Any] = [], caches: [Cache] = [], current: Cache!     // current: the cache that holds the last prompt
    var cap: Int { caches.last!.cap }
    private var headIn: Buf!, headOut: [Buf] = [], head: FnBinding!

    init(dir: URL) async throws {
        let info = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("build.json"))) as! [String: Any]
        let entries = (info["ENTRIES"] as! [[Any]]).map { ($0[0] as! String, $0[1] as! Int, $0[2] as! Int) }
        var chunks: [AIModel] = []
        for c in 0..<NC { chunks.append(try await loadModel(dir.appendingPathComponent("chunk\(c).aimodel"), gpu: false)) }
        let hm = try await loadModel(dir.appendingPathComponent("head.aimodel"), gpu: false); keep += chunks; keep.append(hm)
        var hf: [Int: Fn] = [:]
        for n in [1, 8, 64] { hf[n] = try Fn(hm, "v\(n)") }
        for cap in Set(entries.filter { $0.1 == 64 }.map(\.2)).sorted() {       // sizes that can also read the prompt
            let C = Cache(cap), mine = entries.filter { $0.2 == cap }.sorted { $0.1 < $1.1 }
            var fns: [Int: [Fn]] = [:]
            for (name, T, _) in mine { fns[T] = try chunks.map { try Fn($0, name) } }
            let f0 = fns[mine[0].1]!, NL = f0[0].inputNames.filter { $0.hasPrefix("k") }.count
            var hist: [[String: Buf]] = []
            for c in 0..<NC { var h: [String: Buf] = [:]; for a in ["k", "v"] { for j in 0..<NL { h["\(a)\(j)"] = try f0[c].buf("\(a)\(j)") } }; hist.append(h) }
            C.hist = (0..<NC).flatMap { c in ["k", "v"].flatMap { a in (0..<NL).map { hist[c]["\(a)\($0)"]! } } }
            for (_, T, _) in mine {
                let fs = fns[T]!, e = Entry()
                e.x = try fs[0].buf("x"); e.cos = try fs[0].buf("cos"); e.sin = try fs[0].buf("sin"); e.mask = try fs[0].buf("mask")
                var x = e.x!
                for c in 0..<NC {
                    let y = c + 1 < NC ? try fs[c + 1].buf("x") : try hf[T]?.buf("x") ?? fs[c].buf("y")
                    var ins: [String: Buf] = ["x": x, "cos": e.cos, "sin": e.sin, "mask": e.mask], outs: [String: Buf] = ["y": y]
                    for a in ["k", "v"] { for j in 0..<NL { ins["\(a)\(j)"] = hist[c]["\(a)\(j)"]; let b = try fs[c].buf("\(a)n\(j)"); outs["\(a)n\(j)"] = b; e.news.append(b) } }
                    e.body.append(try FnBinding(fs[c], ins, outs)); x = y
                }
                e.y = x; e.full = e.body
                if let h = hf[T] {
                    let l = try (0..<HP).map { try h.buf("l\($0)") }; e.logits = l
                    e.full.append(try FnBinding(h, ["x": x], Dictionary(uniqueKeysWithValues: l.enumerated().map { ("l\($0.offset)", $0.element) })))
                }
                C.entries[T] = e
            }
            C.sizes = C.entries.keys.sorted(); C.verify = C.sizes.filter { hf[$0] != nil }
            keep.append(fns); caches.append(C)
        }
        current = caches[0]
        headIn = try hf[1]!.buf("x"); headOut = try (0..<HP).map { try hf[1]!.buf("l\($0)") }
        head = try FnBinding(hf[1]!, ["x": headIn], Dictionary(uniqueKeysWithValues: headOut.enumerated().map { ("l\($0.offset)", $0.element) }))
        keep.append(hf)
    }

    func setAside() -> Bool { guard caches.count > 1, current === caches.last! else { return false }; current = caches[0]; return true }
    func bringBack() -> Bool { let kept = current === caches[0]; current = caches.last!; return kept }      // false: it did not fit after all

    private func fit(_ n: Int, _ pool: [Int]) -> Int { pool.first { $0 >= n } ?? pool.last! }

    private func step(_ C: Cache, _ T: Int, _ rows: UnsafePointer<Float16>, start: Int, n: Int, logits: Bool) async throws {
        let e = C.entries[T]!, cap = C.cap, xs = e.x.strides
        memset(e.x.p, 0, e.x.count * 2)
        for t in 0..<n { for d in 0..<width { e.x.p[d * xs[1] + t * xs[3]] = rows[t * width + d] } }
        let cs = e.cos.strides[e.cos.strides.count - 2]
        for t in 0..<T { for j in 0..<(HD / 2) {
            let a = Double(start + t) * freq[j], c = Float16(Foundation.cos(a)), s = Float16(Foundation.sin(a))
            e.cos.p[t * cs + j] = c; e.cos.p[t * cs + j + HD / 2] = c; e.sin.p[t * cs + j] = s; e.sin.p[t * cs + j + HD / 2] = s
        } }
        let ms = e.mask.strides[e.mask.strides.count - 2]
        for t in 0..<T {
            let r = e.mask.p + t * ms
            for i in 0..<(cap + T) { r[i] = i < min(start, cap) || (i >= cap && i <= cap + t) ? 0 : far }
        }
        for b in logits ? e.full : e.body { try await b.run() }
        copy(e.news, 0, C.hist, start, min(n, cap - start))
    }

    private func copy(_ from: [Buf], _ a: Int, _ to: [Buf], _ b: Int, _ n: Int) {
        guard n > 0 else { return }
        for (s, d) in zip(from, to) { for k in 0..<heads { for r in 0..<n {
            memcpy(d.p + k * d.strides[0] + (b + r) * d.strides[1], s.p + k * s.strides[0] + (a + r) * s.strides[1], HD * 2)
        } } }
    }

    /// The most likely token of a row; eight rows are read at once, as they are next to each other in memory.
    private struct Best {
        private let parts: [Buf]
        private var from = -1, ids = [Int](repeating: 0, count: 8)
        init(_ p: [Buf]) { parts = p }
        subscript(_ t: Int) -> Int { mutating get {
            if t / 8 != from { from = t / 8; read(from * 8) }
            return ids[t % 8]
        } }
        private mutating func read(_ t: Int) {
            var top = [Float16](repeating: -.infinity, count: 8)
            for (i, b) in parts.enumerated() {
                let n = b.shape[1], st = b.strides[1]
                if t + 8 <= st {
                    var best = SIMD8<Float16>(repeating: -.infinity), at = SIMD8<UInt16>(repeating: 0)
                    precondition(n <= 65536)
                    for v in 0..<n {
                        let x = UnsafeRawPointer(b.p + v * st + t).loadUnaligned(as: SIMD8<Float16>.self), m = x .> best
                        best.replace(with: x, where: m); at.replace(with: SIMD8<UInt16>(repeating: UInt16(truncatingIfNeeded: v)), where: m)
                    }
                    for k in 0..<8 where best[k] > top[k] { top[k] = best[k]; ids[k] = i * n + Int(at[k]) }
                } else {
                    for v in 0..<n { let x = b.p[v * st + t]; if x > top[0] { top[0] = x; ids[0] = i * n + v } }      // the one-row head
                }
            }
        }
    }

    func generate(_ emb: UnsafePointer<Float16>, n N: Int, reuse: Int, table: Embedding, prefix: [Int], draft: [Int], eos: Set<Int>, stop: ([Int], Int) -> Bool) async throws -> (ids: [Int], calls: Int, ended: Bool) {
        guard N + 72 < cap else { throw RoundtableError("MOSS: too much audio for one window") }
        // The smallest cache that has room for the expected answer (calls take longer the bigger it is); the next one takes over when it is full.
        let expect = N + max(64, draft.count - prefix.count + 48)
        var C = caches.first { expect < $0.cap } ?? caches.last!, s = min(reuse, N - 1), n = 0, calls = 0, verified = 0
        if C !== current { copy(current.hist, 0, C.hist, 0, s); current = C }
        while s < N { n = min(C.sizes.last!, N - s); try await step(C, fit(n, C.sizes), emb + s * width, start: s, n: n, logits: false); calls += 1; s += n }
        let y = C.entries[fit(n, C.sizes)]!.y!
        for d in 0..<width { headIn.p[d * headIn.strides[1]] = y.p[d * y.strides[1] + (n - 1)] }
        try await head.run()
        var first = Best(headOut), next = first[0], out = prefix, d = AlignedDraft(draft), wide = true
        let start = N - prefix.count, rows = UnsafeMutablePointer<Float16>.allocate(capacity: 64 * width); defer { rows.deallocate() }
        while !eos.contains(next), start + out.count + 1 < cap {
            if start + out.count + 1 >= C.cap, let more = caches.first(where: { $0.cap > C.cap }) { copy(C.hist, 0, more.hist, 0, start + out.count); C = more; current = more }
            out.append(next)
            let at = start + out.count - 1, guess = d.propose(out, min((wide ? C.verify.last! : 8) - 1, C.cap - at - 1)), T = fit(1 + guess.count, C.verify)
            for (i, id) in ([next] + guess).enumerated() { table.read(id, to: rows + i * width) }
            try await step(C, T, rows, start: at, n: 1 + guess.count, logits: true); calls += 1
            let l = C.entries[T]!.logits!
            var i = 0, top = Best(l); next = top[0]
            while i < guess.count, next == guess[i] || Mark.close(out, next, guess[i]), !eos.contains(next) { out.append(guess[i]); i += 1; next = top[i] }
            wide = i == guess.count || i >= 8      // where the draft does not fit, 64 rows are a waste: 8 take half the time
            verified += 1
            if stop(out, verified) { return (out, calls, eos.contains(next)) }
        }
        return (out, calls, true)
    }
}
