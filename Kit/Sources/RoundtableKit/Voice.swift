// Who is speaking, by voice: WeSpeaker ResNet34-LM (256-d, Core ML) on kaldi-style filter banks, and the rules that turn
// MOSS's speaker numbers into people. Same rules and thresholds as moss-diarize-ane/eval/rt_merge.py, where they were chosen on
// real-voice recordings (not on the roundtable demo).
import Accelerate
import CoreML
import Foundation

final class VoicePrint {
    private let model: MLModel
    private static let win = 400, hop = 160, nfft = 512, bins = 80
    private let window: [Float], filters: [Float]          // hamming, [bins x 257]
    private let fft = vDSP.FFT(log2n: 9, radix: .radix2, ofType: DSPSplitComplex.self)!

    init(url: URL) throws {
        let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuOnly      // 13 MB, tens of ms; leaves the GPU to MOSS
        model = try MLModel(contentsOf: url, configuration: cfg)
        window = (0..<Self.win).map { Float(0.54 - 0.46 * cos(2 * Double.pi * Double($0) / Double(Self.win - 1))) }
        func mel(_ f: Double) -> Double { 1127 * log(1 + f / 700) }
        let lo = mel(20), step = (mel(8000) - lo) / Double(Self.bins + 1)
        var fb = [Float](repeating: 0, count: Self.bins * 257)
        for b in 0..<Self.bins {
            let l = lo + Double(b) * step, c = l + step, r = c + step
            for k in 0..<256 { let m = mel(Double(k) * 16000 / Double(Self.nfft)); if m > l, m < r { fb[b * 257 + k] = Float(m <= c ? (m - l) / step : (r - m) / step) } }
        }
        filters = fb
    }

    /// Unit-length embedding of 16 kHz mono speech; nil if it is too short.
    func callAsFunction(_ x: [Float]) -> [Float]? {
        let T = x.count < Self.win ? 0 : 1 + (x.count - Self.win) / Self.hop
        guard T >= 25 else { return nil }
        var power = [Float](repeating: 0, count: 257 * T)                  // [257 x T]
        var re = [Float](repeating: 0, count: 256), im = re, frame = [Float](repeating: 0, count: Self.nfft)
        for t in 0..<T {
            var f = Array(x[(t * Self.hop)..<(t * Self.hop + Self.win)]).map { $0 * 32768 }
            let mean = f.reduce(0, +) / Float(Self.win); for i in 0..<Self.win { f[i] -= mean }
            for i in stride(from: Self.win - 1, to: 0, by: -1) { f[i] -= 0.97 * f[i - 1] }
            f[0] -= 0.97 * f[0]
            for i in 0..<Self.nfft { frame[i] = i < Self.win ? f[i] * window[i] : 0 }
            re.withUnsafeMutableBufferPointer { r in im.withUnsafeMutableBufferPointer { m in
                var z = DSPSplitComplex(realp: r.baseAddress!, imagp: m.baseAddress!)
                frame.withUnsafeBytes { vDSP_ctoz($0.bindMemory(to: DSPComplex.self).baseAddress!, 2, &z, 1, 256) }
                fft.forward(input: z, output: &z)
                power[t] = (r[0] / 2) * (r[0] / 2)
                for k in 1..<256 { power[k * T + t] = (r[k] * r[k] + m[k] * m[k]) / 4 }      // vDSP's real FFT is scaled by 2
            } }
        }
        var fb = [Float](repeating: 0, count: Self.bins * T)
        vDSP_mmul(filters, 1, power, 1, &fb, 1, vDSP_Length(Self.bins), vDSP_Length(T), 257)
        guard let a = try? MLMultiArray(shape: [1, NSNumber(value: T), 80], dataType: .float32) else { return nil }
        a.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in
            for b in 0..<Self.bins {
                var s: Float = 0
                for t in 0..<T { let v = log(max(fb[b * T + t], 1.1920929e-07)); fb[b * T + t] = v; s += v }
                s /= Float(T)
                for t in 0..<T { p[t * 80 + b] = fb[b * T + t] - s }
            }
        }
        guard let o = try? model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["feats": a])), let e = o.featureValue(for: "embs")?.multiArrayValue else { return nil }
        let v = (0..<256).map { e[$0].floatValue }, n = v.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
        return n > 0 ? v.map { $0 / n } : nil
    }
}

/// One line of MOSS's answer, in seconds of the stream. `person` is nil while the voice has not been heard long enough.
public struct MossSegment: Codable, Sendable, Equatable {
    public var start: Double, end: Double, label: String, text: String
    public var person: Int?
}

/// Walks the segments in time order. A new number joins the most similar known person (cosine >= join) or founds one; a known
/// number stays unless another person fits clearly better or the voice does not fit its person at all; people who overlap in time are
/// never the same; a piece under `sure` seconds never founds a person.
struct People {
    private(set) var sums: [[Float]] = []
    private var heard: [Double] = []        // seconds of each person's voice with nobody talking across; below `sure` it proves nothing
    let limit: Int
    private let join: Float = 0.6, margin: Float = 0.15, split: Float = 0.5, gap = 0.4, least = 0.5, sure = 1.5, loose: Float = 0.3
    /// While MOSS says it is still the same speaker, a voice has to be heard this long to be somebody else (1.5 s of a distant
    /// microphone made one person hop between seats; 2.2 s was no worse on any test recording, 3 s was).
    private let apart = 2.2
    init(limit: Int) { self.limit = limit }

    /// People found since the first `fixed` get the numbers they had in the previous answer, so that nobody changes seats just because
    /// somebody before them was added or dropped.
    mutating func keepNumbers(_ segs: inout [MossSegment], as old: [MossSegment], fixed: Int) {
        let n = sums.count
        guard fixed < n else { return }
        var shared: [(Double, Int, Int)] = []
        for p in fixed..<n { for q in fixed..<n {
            var t = 0.0
            for a in segs where a.person == p { for b in old where b.person == q { t += max(0, min(a.end, b.end) - max(a.start, b.start)) } }
            if t > 0 { shared.append((t, p, q)) }
        } }
        var to: [Int: Int] = [:]
        for (_, p, q) in shared.sorted(by: { ($0.0, $1.1) > ($1.0, $0.1) }) where to[p] == nil && !to.values.contains(q) { to[p] = q }
        var free = (fixed..<n).filter { !to.values.contains($0) }
        for p in fixed..<n where to[p] == nil { to[p] = free.removeFirst() }
        let was = sums, long = heard
        for (p, q) in to { sums[q] = was[p]; heard[q] = long[p] }
        for i in segs.indices { if let p = segs[i].person, let q = to[p] { segs[i].person = q } }
    }

    private struct Turn { var label: String; var idx: [Int]; var clean: [(Double, Double)] = []; var start = 0.0, end = 0.0; var secs: Double { clean.reduce(0) { $0 + $1.1 - $1.0 } } }

    /// The person of the carried line that covers most of a turn, if it covers at least half of it.
    private static func heir(_ turn: [MossSegment], _ carried: [MossSegment]) -> Int? {
        let shared = carried.map { c in (turn.reduce(0.0) { $0 + max(0, min($1.end, c.end) - max($1.start, c.start)) } / max(c.end - c.start, turn.reduce(0.0) { $0 + $1.end - $1.start }, 0.1), c.person) }
        guard let best = shared.max(by: { $0.0 < $1.0 }), best.0 >= 0.5 else { return nil }
        return best.1
    }

    private func turns(_ s: [MossSegment]) -> [Turn] {
        var out: [Turn] = []
        for i in s.indices.sorted(by: { s[$0].start < s[$1].start }) {
            if let l = out.last, l.label == s[i].label, s[i].start - s[l.idx.last!].end < gap { out[out.count - 1].idx.append(i) } else { out.append(Turn(label: s[i].label, idx: [i])) }
        }
        for k in out.indices {
            for i in out[k].idx {
                var cut = [(s[i].start, s[i].end)]
                for o in s where o.label != out[k].label { cut = cut.flatMap { [($0.0, min($0.1, o.start)), (max($0.0, o.end), $0.1)] }.filter { $0.1 - $0.0 > 0.1 } }
                out[k].clean += cut
            }
            out[k].start = out[k].idx.map { s[$0].start }.min()!; out[k].end = out[k].idx.map { s[$0].end }.max()!
        }
        return out
    }

    /// Fills in `person`. `voice` returns the embedding of the given pieces of the stream. With `settle`, nothing stays undecided.
    /// `carried`: lines the previous window also heard, with the person its numbers stood for. MOSS counts from S01 again in a new
    /// window, and where people talk across each other the voice alone cannot tell who it is.
    mutating func assign(_ segs: inout [MossSegment], settle: Bool, carried: [MossSegment] = [], voice: ([(Double, Double)]) -> [Float]?) {
        let T = turns(segs)
        var of: [String: Int] = [:], who = [Int?](repeating: nil, count: T.count), late: [(Int, Int?, [Float]?)] = []
        for k in T.indices {
            let t = T[k], v = t.secs >= least ? voice(t.clean) : nil
            var p = of[t.label] ?? Self.heir(t.idx.map { segs[$0] }, carried), sim: [Float] = []
            if let v {
                let busy = Set((0..<k).filter { T[$0].label != t.label && min(t.end, T[$0].end) - max(t.start, T[$0].start) > 0.3 }.compactMap { who[$0] })
                sim = sums.indices.map { q in
                    let n = sums[q].reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
                    return n == 0 || (busy.contains(q) && q != p) ? -1 : zip(v, sums[q]).reduce(Float(0)) { $0 + $1.0 * $1.1 } / n
                }
                let q = sim.indices.max { sim[$0] < sim[$1] }
                if let q, sim[q] >= join, p == nil || (q != p && sim[q] > sim[p!] + margin) { p = q }
                else if let old = p, sim[old] < split, heard[old] >= sure, t.secs >= apart { p = q != old && q != nil && sim[q!] >= join ? q : nil; if p == nil, sums.count >= limit { p = q } }
            }
            if p == nil, t.secs < sure {
                late.append((k, T.indices.first { $0 > k && T[$0].label == t.label }, v)); continue
            }
            if p == nil {
                if sums.count < limit { p = sums.count; sums.append([Float](repeating: 0, count: 256)); heard.append(0) }
                else { p = sim.indices.max { sim[$0] < sim[$1] } ?? 0 }          // every seat is taken
            }
            of[t.label] = p; who[k] = p
            if let v { let w = Float(min(t.secs, 10)); for i in 0..<256 { sums[p!][i] += v[i] * w }; heard[p!] += t.secs }
        }
        for (k, next, v) in late.reversed() {
            if let next, let p = who[next] { who[k] = p; continue }
            guard settle else { continue }
            // A lone short remark: the closest voice, a new person only if nobody is near.
            let sim = v.map { v in sums.map { s in zip(v, s).reduce(Float(0)) { $0 + $1.0 * $1.1 } / max(s.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot(), 1e-9) } } ?? []
            let q = sim.indices.max { sim[$0] < sim[$1] }
            if let q, sim[q] >= loose || sums.count >= limit { who[k] = q }
            else if sums.count < limit { who[k] = sums.count; sums.append(v ?? [Float](repeating: 0, count: 256)); heard.append(v == nil ? 0 : T[k].secs) }
            else { who[k] = 0 }
        }
        for k in T.indices { for i in T[k].idx { segs[i].person = who[k] } }
    }
}
