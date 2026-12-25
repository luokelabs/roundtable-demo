// Qwen3.5-0.8B tree model on the ANE: copied from ios-asr-tidy/Sources/Tidy.swift (Swift port of q35-tree/tree_ime.py).
// Used by the transcribe + tidy page only.
// Builds from 2026-12-24 on return what each row adds to the DeltaNet states (kh, vn, cum), and `accept` adds the rows
// that turned out right; older builds return the committed state itself (rec_out). Both load, see `lazy`.
import CoreAI
import Foundation

// MARK: strided fp16 helpers -------------------------------------------------------------------------------------

extension Buf {
    @inline(__always) func at(_ i: [Int]) -> Int { var o = 0; for k in 0..<i.count { o += i[k] * strides[k] }; return o }
    func zero() { memset(surface.baseAddress, 0, surface.allocationSize) }
    /// every element of the tensor in row-major order -> callback(linear index, element offset)
    func forEach(_ f: (Int, Int) -> Void) {
        let n = shape.reduce(1, *); var idx = [Int](repeating: 0, count: shape.count)
        for li in 0..<n {
            var off = 0; for k in 0..<shape.count { off += idx[k] * strides[k] }
            f(li, off)
            var k = shape.count - 1
            while k >= 0 { idx[k] += 1; if idx[k] < shape[k] { break }; idx[k] = 0; k -= 1 }
        }
    }
    func fill(_ v: Float16) { forEach { _, o in p[o] = v } }
    /// copy all of `src` (same shape) into self
    func copy(from src: Buf) {
        if src.shape == shape && src.strides == strides { memcpy(p, src.p, min(surface.allocationSize, src.surface.allocationSize)); return }
        var offs: [Int] = []; offs.reserveCapacity(shape.reduce(1, *)); src.forEach { _, o in offs.append(o) }
        forEach { li, o in p[o] = src.p[offs[li]] }
    }
    func snapshot() -> Data { Data(bytes: surface.baseAddress, count: surface.allocationSize) }
    func restore(_ d: Data) { d.withUnsafeBytes { memcpy(surface.baseAddress, $0.baseAddress!, min(d.count, surface.allocationSize)) } }
}

final class NpyF16 {
    let base: UnsafeMutableRawPointer, size: Int, cols: Int, data: Int
    init(_ url: URL, cols: Int) throws {
        let fd = open(url.path, O_RDONLY); guard fd >= 0 else { throw ProbeError("open \(url.lastPathComponent)") }
        var st = stat(); fstat(fd, &st); size = Int(st.st_size)
        guard let m = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), m != MAP_FAILED else { throw ProbeError("mmap npy") }
        close(fd); base = m; self.cols = cols
        let hl = Int(m.load(fromByteOffset: 8, as: UInt16.self)); data = 10 + hl
    }
    func row(_ i: Int) -> UnsafePointer<Float16> { UnsafePointer((base + data + i * cols * 2).assumingMemoryBound(to: Float16.self)) }
}

// MARK: ANE tree model -------------------------------------------------------------------------------------------

struct TNode { let tok: Int; let parent: Int }

final class TreeModel {
    struct Man: Decodable { let Ts: [Int]; let PTs: [Int]; let KV: Int; let chunks: [Ch]; let head: String
        struct Ch: Decodable { let file: String; let gdn_j: [Int]; let att_j: [Int] } }
    struct Entry { let binds: [FnBinding]; let io: [String: Buf]; let rows: [String: Buf]; let recOut: [String: Buf]; let shares: [String: Share]; let kvNew: [String: Buf]; let head: [String: Buf] }
    struct Share { let k: Buf, v: Buf, gate: Buf }
    struct PEntry { let binds: [FnBinding]; let io: [String: Buf]; let y: Buf; let convNew: [String: Buf]; let recOut: [String: Buf]; let kvNew: [String: Buf] }

    var keep: [Any] = []
    let Ts: [Int], KV: Int, man: Man, emb: NpyF16
    var kv: [String: Buf] = [:], rec: [String: Buf] = [:], conv: [String: Buf] = [:]
    let mask: Buf
    var e: [Int: Entry] = [:], pe: [Int: PEntry] = [:]
    var hplan: FnBinding? = nil, hx: Buf? = nil, ho: [String: Buf] = [:]
    var pos = 0, lastArg = 0, calls = 0
    let lazy: Bool                                   // the build returns shares, so rows can be committed after a call
    private var tried: (entry: Entry, chain: Int)?   // the last call and how many of its first rows form a chain
    let inv: [Double] = (0..<32).map { 1.0 / pow(1e7, Double(2 * $0) / 64.0) }   // rot 64 of head_dim 256, theta 1e7
    var callMs: [Double] = []

    /// `rows`: loads only the smallest entry and the smallest one that holds this many rows (nil: every entry).
    init(dir: URL, emb: NpyF16, rows need: Int?) async throws {
        man = try JSONDecoder().decode(Man.self, from: Data(contentsOf: dir.appendingPathComponent("manifest.json")))
        let all = man.Ts.sorted()
        guard let least = all.first, let big = all.first(where: { $0 >= need ?? 0 }) else { throw ProbeError("no entry of \(need ?? 0) rows") }
        Ts = need == nil ? all : Array(Set([least, big])).sorted(); KV = man.KV; self.emb = emb
        var models: [AIModel] = []
        for ch in man.chunks { models.append(try await loadModel(dir.appendingPathComponent(ch.file), gpu: false)) }
        let head = try await loadModel(dir.appendingPathComponent(man.head), gpu: false)
        keep += models; keep.append(head)
        let T0 = Ts[0]
        let f0 = try models.map { try Fn($0, "t\(T0)") }
        for (i, ch) in man.chunks.enumerated() {
            for j in ch.att_j { for s in ["k", "v"] { kv["\(i)\(s)\(j)"] = try f0[i].buf("\(s)\(j)") } }
            for j in ch.gdn_j { rec["\(i)_\(j)"] = try f0[i].buf("rec\(j)"); conv["\(i)_\(j)"] = try f0[i].buf("conv\(j)") }
        }
        mask = try f0[0].buf("mask")
        let own = ["cos", "sin", "anc", "tsel", "cmask", "clast"].filter { f0[0].inputNames.contains($0) }
        lazy = !own.contains("cmask")
        keep.append(f0)
        for T in Ts {
            let fn = try models.map { try Fn($0, "t\(T)") }; let hf = try Fn(head, "t\(T)")
            var io: [String: Buf] = [:]
            for n in ["x"] + own { io[n] = try fn[0].buf(n) }
            var binds: [FnBinding] = [], x = io["x"]!, rows: [String: Buf] = [:], ro: [String: Buf] = [:], sh: [String: Share] = [:], kn: [String: Buf] = [:]
            for (i, ch) in man.chunks.enumerated() {
                let y = i + 1 < man.chunks.count ? try fn[i + 1].buf("x") : try hf.buf("x")
                var ins: [String: Buf] = ["x": x, "mask": mask], outs: [String: Buf] = ["y": y]
                for n in own { ins[n] = io[n]! }
                for j in ch.gdn_j {
                    ins["conv\(j)"] = conv["\(i)_\(j)"]!; ins["rec\(j)"] = rec["\(i)_\(j)"]!
                    let r = try fn[i].buf("rows\(j)"); outs["rows\(j)"] = r; rows["\(i)_\(j)"] = r
                    if lazy {
                        let s = Share(k: try fn[i].buf("kh\(j)"), v: try fn[i].buf("vn\(j)"), gate: try fn[i].buf("cum\(j)"))
                        outs["kh\(j)"] = s.k; outs["vn\(j)"] = s.v; outs["cum\(j)"] = s.gate; sh["\(i)_\(j)"] = s
                    } else { let o = try fn[i].buf("rec_out\(j)"); outs["rec_out\(j)"] = o; ro["\(i)_\(j)"] = o }
                }
                for j in ch.att_j {
                    ins["k\(j)"] = kv["\(i)k\(j)"]!; ins["v\(j)"] = kv["\(i)v\(j)"]!
                    for s in ["k", "v"] { let b = try fn[i].buf("\(s)\(j)_new"); outs["\(s)\(j)_new"] = b; kn["\(i)\(s)\(j)"] = b }
                }
                binds.append(try FnBinding(fn[i], ins, outs)); x = y
            }
            var hout: [String: Buf] = [:]; for n in ["logits", "pm", "ps"] { hout[n] = try hf.buf(n) }
            binds.append(try FnBinding(hf, ["x": x], hout))
            e[T] = Entry(binds: binds, io: io, rows: rows, recOut: ro, shares: sh, kvNew: kn, head: hout)
            keep.append(fn); keep.append(hf)
        }
        for TP in man.PTs {
            let fn = try models.map { try Fn($0, "p\(TP)") }
            var io: [String: Buf] = [:]
            for n in ["x", "cos", "sin", "valid", "sel_out"] { io[n] = try fn[0].buf(n) }
            var binds: [FnBinding] = [], x = io["x"]!, cn: [String: Buf] = [:], ro: [String: Buf] = [:], kn: [String: Buf] = [:]
            for (i, ch) in man.chunks.enumerated() {
                let y = i + 1 < man.chunks.count ? try fn[i + 1].buf("x") : try fn[i].buf("y")
                var ins: [String: Buf] = ["x": x, "mask": mask], outs: [String: Buf] = ["y": y]
                for n in ["cos", "sin", "valid", "sel_out"] { ins[n] = io[n]! }
                for j in ch.gdn_j {
                    ins["conv\(j)"] = conv["\(i)_\(j)"]!; ins["rec\(j)"] = rec["\(i)_\(j)"]!
                    let c = try fn[i].buf("conv_new\(j)"), o = try fn[i].buf("rec_out\(j)"); outs["conv_new\(j)"] = c; outs["rec_out\(j)"] = o
                    cn["\(i)_\(j)"] = c; ro["\(i)_\(j)"] = o
                }
                for j in ch.att_j {
                    ins["k\(j)"] = kv["\(i)k\(j)"]!; ins["v\(j)"] = kv["\(i)v\(j)"]!
                    for s in ["k", "v"] { let b = try fn[i].buf("\(s)\(j)_new"); outs["\(s)\(j)_new"] = b; kn["\(i)\(s)\(j)"] = b }
                }
                binds.append(try FnBinding(fn[i], ins, outs)); x = y
            }
            pe[TP] = PEntry(binds: binds, io: io, y: x, convNew: cn, recOut: ro, kvNew: kn)
            keep.append(fn)
        }
        if !pe.isEmpty {
            let hf = try Fn(head, "t\(T0)"); let x = try hf.buf("x")
            for n in ["logits", "pm", "ps"] { ho[n] = try hf.buf(n) }
            hplan = try FnBinding(hf, ["x": x], ho); hx = x; keep.append(hf)
        }
        reset()
    }

    func describe() -> [String: Any] {
        var d: [String: Any] = ["Ts": Ts, "PTs": man.PTs]
        if let a = e[Ts[0]] { for (k, b) in a.io { d["t_\(k)"] = "\(b.shape) \(b.strides)" }; for (k, b) in a.head { d["h_\(k)"] = "\(b.shape) \(b.strides)" } }
        d["mask"] = "\(mask.shape) \(mask.strides)"; if let b = kv.first?.value { d["kv"] = "\(b.shape) \(b.strides)" }
        if let b = rec.first?.value { d["rec"] = "\(b.shape) \(b.strides)" }; if let b = conv.first?.value { d["conv"] = "\(b.shape) \(b.strides)" }
        if let a = e[Ts[0]], let b = a.rows.first?.value { d["rows"] = "\(b.shape) \(b.strides)" }
        if let a = e[Ts[0]], let b = a.kvNew.first?.value { d["kv_new"] = "\(b.shape) \(b.strides)" }
        return d
    }

    func reset() { for b in rec.values { b.zero() }; for b in conv.values { b.zero() }; pos = 0; tried = nil }
    struct Snap { let pos: Int; let last: Int; let rec: [String: Data]; let conv: [String: Data] }
    func snapshot() -> Snap { Snap(pos: pos, last: lastArg, rec: rec.mapValues { $0.snapshot() }, conv: conv.mapValues { $0.snapshot() }) }
    func restore(_ s: Snap) { for (k, b) in rec { b.restore(s.rec[k]!) }; for (k, b) in conv { b.restore(s.conv[k]!) }; pos = s.pos; lastArg = s.last; tried = nil }

    func writeX(_ x: Buf, _ ids: [Int], T: Int) {
        x.zero(); let s1 = x.strides[1], s3 = x.strides[3]
        for (t, id) in ids.enumerated() { let r = emb.row(id); for d in 0..<x.shape[1] { x.p[d * s1 + t * s3] = r[d] } }
    }
    func writeRope(_ cos: Buf, _ sin: Buf, _ posv: [Double]) {
        let s0 = cos.strides[0], s1 = cos.strides[1]
        for (t, pv) in posv.enumerated() { for j in 0..<32 {
            let a = pv * inv[j], c = Float16(Foundation.cos(a)), s = Float16(Foundation.sin(a))
            cos.p[t * s0 + j * s1] = c; cos.p[t * s0 + (j + 32) * s1] = c; sin.p[t * s0 + j * s1] = s; sin.p[t * s0 + (j + 32) * s1] = s
        } }
    }
    func writeMask() { mask.fill(Float16(-10000)); for i in 0..<pos { mask.p[i * mask.strides[1]] = 0 } }
    func appendKV(_ src: [String: Buf], n: Int) {
        for (k, b) in kv { let s = src[k]!
            for h in 0..<b.shape[0] { for t in 0..<n { for d in 0..<b.shape[2] { b.p[h * b.strides[0] + (pos + t) * b.strides[1] + d * b.strides[2]] = s.p[h * s.strides[0] + t * s.strides[1] + d * s.strides[2]] } } }
        }
    }
    /// argmax of one logits row: the part with the largest pm (per-part max from the head), then that part only
    func argmax(_ lg: Buf, row r: Int, pm: Buf? = nil) -> Int {
        let s0 = lg.strides[0], s1 = lg.strides[1], V = lg.shape[1]
        var lo = 0, hi = V
        if let pm, pm.shape[1] > 1 {
            var bp = 0, bv = -Float.infinity
            for k in 0..<pm.shape[1] { let x = Float(pm.p[r * pm.strides[0] + k * pm.strides[1]]); if x > bv { bv = x; bp = k } }
            let w = V / pm.shape[1]; lo = bp * w; hi = bp == pm.shape[1] - 1 ? V : lo + w
        }
        var best = -Float.infinity, bi = 0
        for v in lo..<hi { let x = Float(lg.p[r * s0 + v * s1]); if x > best { best = x; bi = v } }
        return bi
    }
    func logitsRow(_ lg: Buf, row r: Int) -> [Float] { (0..<lg.shape[1]).map { Float(lg.p[r * lg.strides[0] + $0 * lg.strides[1]]) } }
    func runBinds(_ bs: [FnBinding]) async throws { let t0 = nowMs(); for b in bs { try await b.run() }; callMs.append(nowMs() - t0); calls += 1 }

    /// nodes in topological order (parent: row index or -1); rows 0..<commit are a chain from the root and get committed.
    /// Returns the head buffers (logits rows = nodes).
    @discardableResult
    func run(_ nodes: [TNode], commit: Int, forceT: Int? = nil) async throws -> Buf {
        let n = nodes.count
        let T = forceT ?? Ts.first { $0 >= n }!
        let en = e[T]!, io = en.io
        let anc = io["anc"]!, tsel = io["tsel"]!
        anc.zero(); tsel.zero()
        var depth = [Int](repeating: 0, count: n)
        let a0 = anc.strides[0], a1 = anc.strides[1]
        for (i, nd) in nodes.enumerated() {
            let p = nd.parent
            depth[i] = p < 0 ? 0 : depth[p] + 1
            if p >= 0 { for c in 0..<T { anc.p[i * a0 + c * a1] = anc.p[p * a0 + c * a1] } }
            anc.p[i * a0 + i * a1] = 1
            var a = p
            for k in 1...3 {
                if a >= 0 { tsel.p[tsel.at([k - 1, i, 3 + a])] = 1; a = nodes[a].parent }
                else { let back = k - depth[i]; tsel.p[tsel.at([k - 1, i, 3 - back])] = 1 }
            }
        }
        for i in n..<T { anc.p[i * a0 + i * a1] = 1 }
        writeX(io["x"]!, nodes.map { $0.tok }, T: T)
        writeRope(io["cos"]!, io["sin"]!, (0..<T).map { $0 < n ? Double(pos + depth[$0]) : 0 })
        writeMask()
        if let cm = io["cmask"], let cl = io["clast"] {
            cm.zero(); cl.zero()
            if commit > 0 { for t in 0..<commit { cm.p[t * cm.strides[1]] = 1 }; cl.p[(commit - 1) * cl.strides[1]] = 1 }
        }
        try await runBinds(en.binds)
        tried = (en, nodes.enumerated().prefix { $0.element.parent == $0.offset - 1 }.count)
        if commit > 0 { try self.commit(commit) }
        return en.head["logits"]!
    }

    /// Commits rows 0..<n of the last `run(_, commit: 0)`, a chain from the root, once it is known they were right.
    func accept(_ n: Int) throws {
        guard lazy else { throw ProbeError("this build commits rows only inside the call") }
        try commit(n)
    }

    private func commit(_ n: Int) throws {
        guard let (en, chain) = tried, n > 0, n <= chain else { throw ProbeError("cannot commit \(n) rows") }
        tried = nil
        if lazy {
            let pairs = rec.map { ($0.value, en.shares[$0.key]!) }
            DispatchQueue.concurrentPerform(iterations: pairs.count) { Self.fold(pairs[$0].0, pairs[$0].1, n) }
        } else { for (k, b) in rec { b.copy(from: en.recOut[k]!) } }
        for (k, b) in conv { let r = en.rows[k]!   // rows = [history 3 ; T rows]: new history = rows[n ..< n+3]
            for t in 0..<3 { for c in 0..<b.shape[1] { b.p[t * b.strides[0] + c * b.strides[1]] = r.p[(n + t) * r.strides[0] + c * r.strides[1]] } }
        }
        appendKV(en.kvNew, n: n)
        pos += n
        lastArg = argmax(en.head["logits"]!, row: n - 1, pm: en.head["pm"])
    }

    /// The model's own state update, per head: rec * exp(g[n-1]) + sum over rows of exp(g[n-1] - g[i]) * k[i] times v[i].
    private static func fold(_ rec: Buf, _ s: Share, _ n: Int) {
        typealias H = SIMD16<Float16>                 // fp16 like the ANE's own update
        let (rs, ks, vs, gs) = (rec.strides, s.k.strides, s.v.strides, s.gate.strides), blocks = rec.shape[2] / 16
        let (heads, rows, recP, kP, vP, gP) = (rec.shape[0], rec.shape[1], rec.p, s.k.p, s.v.p, s.gate.p)
        precondition(rs[2] == 1 && vs[2] == 1 && [rec.shape[2], rs[0], rs[1], vs[0], vs[1]].allSatisfy { $0 % 16 == 0 })   // 32-byte aligned rows
        for h in 0..<heads {
            let last = Float(gP[h * gs[0] + (n - 1) * gs[1]]), keep = Float16(exp(last))
            let w = (0..<n).map { Float16(exp(min(0, last - Float(gP[h * gs[0] + $0 * gs[1]])))) }
            for r in 0..<rows {
                let out = UnsafeMutableRawPointer(recP + h * rs[0] + r * rs[1]).assumingMemoryBound(to: H.self)
                for d in 0..<blocks { out[d] *= keep }
                for i in 0..<n {
                    let c = H(repeating: w[i] * kP[h * ks[0] + i * ks[1] + r * ks[2]])
                    let v = UnsafeRawPointer(vP + h * vs[0] + i * vs[1]).assumingMemoryBound(to: H.self)
                    for d in 0..<blocks { out[d].addProduct(c, v[d]) }
                }
            }
        }
    }

    /// up to TP ids of one sequence through p<TP>, head on the last row
    func prefill(_ ids: [Int]) async throws {
        tried = nil
        let n = ids.count, TP = pe.keys.sorted().first { $0 >= n }!
        let en = pe[TP]!, io = en.io
        writeX(io["x"]!, ids, T: TP)
        writeRope(io["cos"]!, io["sin"]!, (0..<TP).map { Double(min(pos + $0, pos + n - 1)) })
        let va = io["valid"]!; va.zero(); for t in 0..<n { va.p[t * va.strides[1]] = 1 }
        let so = io["sel_out"]!; so.zero(); for k in 0..<3 { so.p[so.at([k, n + k])] = 1 }
        writeMask()
        try await runBinds(en.binds)
        let hx = hx!; hx.zero()
        for d in 0..<hx.shape[1] { hx.p[d * hx.strides[1]] = en.y.p[d * en.y.strides[1] + (n - 1) * en.y.strides[3]] }
        try await runBinds([hplan!])
        for (k, b) in rec { b.copy(from: en.recOut[k]!) }
        for (k, b) in conv { b.copy(from: en.convNew[k]!) }
        appendKV(en.kvNew, n: n)
        pos += n
        lastArg = argmax(ho["logits"]!, row: 0, pm: ho["pm"])
    }

    /// commit ids: p64 blocks when longer than 8, else chains through the tree entries. Returns argmax after the last id.
    func feed(_ ids: [Int]) async throws -> Int {
        let TP = pe.keys.max() ?? 0; var a = 0
        while a < ids.count {
            let r = ids.count - a
            if TP > 0 && r > 8 { let blk = Array(ids[a..<min(ids.count, a + TP)]); try await prefill(blk); a += blk.count }
            else { let blk = Array(ids[a..<min(ids.count, a + 8)]); try await run(blk.enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }, commit: blk.count); a += blk.count }
        }
        return lastArg
    }
}

// MARK: generation (tidy2.generate) ------------------------------------------------------------------------------

