// What else the recognizer considered at each position, for input methods and editors that let the user fix a word.
// The decoder already returns a score for every token, so this only reads them; the recognized text does not change.
// See docs/asr-alternatives.md.
import Accelerate
import Foundation

public struct AlternativeOptions: Sendable {
    /// Tokens looked at per position, the chosen one included.
    public var topK: Int
    /// Alternatives less likely than this are dropped.
    public var minProb: Float
    /// A segment below this that has an alternative is marked `uncertain`.
    public var confidence: Float
    public init(topK: Int = 5, minProb: Float = 0.025, confidence: Float = 0.9) {
        self.topK = max(1, topK); self.minProb = minProb; self.confidence = confidence
    }
}

/// A piece of the recognized text: usually one Chinese character or word, or one English word or part of a word.
public struct TranscriptSegment: Codable, Equatable, Sendable {
    public struct Alternative: Codable, Equatable, Sendable {
        /// Replaces the segment's text as is (an English word keeps its leading space).
        public let text: String
        public let prob: Float
    }
    /// The segments of a transcript joined together are its `text`.
    public internal(set) var text: String
    /// Probability of this text given everything before it.
    public let prob: Float
    public let uncertain: Bool
    /// Most likely first. Empty for punctuation.
    public let alternatives: [Alternative]
}

/// One decoding step: the chosen token's probability and the runners-up.
struct TokenStat {
    let prob: Float
    let others: [(id: Int, prob: Float)]
}

/// Best token of column `t` of the head output (vocabulary rows split over `parts`), with the softmax probabilities of
/// the `k` best. Ties go to the lower id, as in `Decoder.amax`.
func topTokens(_ parts: [Buf], _ t: Int, k: Int) -> (id: Int, stat: TokenStat) {
    var ids = [Int](repeating: 0, count: k), vals = [Float](repeating: -.infinity, count: k)
    var x = [Float](repeating: 0, count: parts.reduce(0) { $0 + $1.shape[1] })
    var n = 0
    x.withUnsafeMutableBufferPointer { x in
        for b in parts {
            let st = b.strides[1]
            for v in 0..<b.shape[1] {
                let s = Float(b.p[v * st + t]); x[n] = s
                if s > vals[k - 1] {
                    var j = k - 1
                    while j > 0, s > vals[j - 1] { vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; j -= 1 }
                    vals[j] = s; ids[j] = n
                }
                n += 1
            }
        }
    }
    let best = vals[0]
    let sum = vDSP.sum(vForce.exp(vDSP.add(-best, x)))
    let p = vals.map { exp($0 - best) / sum }
    return (ids[0], TokenStat(prob: p[0], others: (1..<k).map { (ids[$0], p[$0]) }))
}

/// Groups tokens into pieces of valid text and turns the runners-up into replacements for them.
/// A rare character is spelled with two or three tokens, none of which is text by itself.
func makeSegments(_ ids: ArraySlice<Int>, _ stats: ArraySlice<TokenStat>, vocab: [Int: [UInt8]], options o: AlternativeOptions) -> [TranscriptSegment] {
    let toks = zip(ids, stats).compactMap { id, s in vocab[id].flatMap { $0.isEmpty ? nil : (bytes: $0, stat: s) } }
    func continues(_ b: [UInt8]) -> Bool { b[0] & 0xC0 == 0x80 }   // starts in the middle of a character
    var out: [TranscriptSegment] = [], i = 0
    while i < toks.count {
        var j = i + 1
        while j < toks.count, continues(toks[j].bytes) { j += 1 }
        let text = String(decoding: toks[i..<j].flatMap(\.bytes), as: UTF8.self)
        let rest = toks[i...].flatMap(\.bytes)      // what was recognized from here on
        var alts: [TranscriptSegment.Alternative] = [], prefix: [UInt8] = [], p: Float = 1
        for t in toks[i..<j] {
            if hasWord(text) {
                for c in t.stat.others where p * c.prob >= o.minProb {
                    guard let b = vocab[c.id], !b.isEmpty else { continue }      // special tokens
                    let whole = prefix + b
                    // The start of the recognized text itself, only cut into tokens differently ("今" + "天" for "今天").
                    if rest.starts(with: whole) { continue }
                    guard let s = String(validating: whole, as: UTF8.self), hasWord(s),
                          s.trimmingCharacters(in: .whitespaces) != text.trimmingCharacters(in: .whitespaces),
                          !alts.contains(where: { $0.text == s }) else { continue }
                    alts.append(.init(text: s, prob: p * c.prob))
                }
            }
            prefix += t.bytes; p *= t.stat.prob
        }
        alts.sort { $0.prob > $1.prob }
        out.append(TranscriptSegment(text: text, prob: p, uncertain: p < o.confidence && !alts.isEmpty, alternatives: alts))
        i = j
    }
    // The transcript is trimmed, so its segments are too.
    let ws = CharacterSet.whitespacesAndNewlines
    while let f = out.first {
        let s = String(f.text.unicodeScalars.drop { ws.contains($0) })
        if s.isEmpty { out.removeFirst() } else { out[0].text = s; break }
    }
    while let l = out.last {
        var s = l.text.unicodeScalars
        while let c = s.last, ws.contains(c) { s.removeLast() }
        if s.isEmpty { out.removeLast() } else { out[out.count - 1].text = String(s); break }
    }
    return out
}

private func hasWord(_ s: String) -> Bool { s.unicodeScalars.contains { CharacterSet.alphanumerics.contains($0) } }
