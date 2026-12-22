// Byte-level BPE for Qwen3.5 (tokenizer.json: NFC, Qwen regex split, GPT-2 byte alphabet, ranked merges).
// Enough for plain text prompts: special tokens are only decoded, never matched in the input.
import Foundation

final class BPETokenizer {
    private let vocab: [String: Int]
    private let ranks: [String: Int]               // "a b" -> merge rank
    private let pieces: [Int: [UInt8]]             // id -> bytes
    private let toChar: [Character]                // byte -> alphabet char
    private let split: NSRegularExpression
    private var cache: [String: [Int]] = [:]

    init(url: URL) throws {
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let model = j["model"] as! [String: Any]
        vocab = model["vocab"] as! [String: Int]
        var r: [String: Int] = [:]
        for (i, m) in (model["merges"] as! [Any]).enumerated() {
            if let p = m as? [String] { r[p[0] + " " + p[1]] = i } else if let s = m as? String { r[s] = i }
        }
        ranks = r
        var chars = [Character](repeating: " ", count: 256), back: [Character: UInt8] = [:], extra: UInt32 = 256
        for b in 0..<256 as Range<UInt32> {
            let printable = (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b)
            let c = Character(Unicode.Scalar(printable ? b : extra)!)
            if !printable { extra += 1 }
            chars[Int(b)] = c; back[c] = UInt8(b)
        }
        toChar = chars
        var p: [Int: [UInt8]] = [:]
        for (w, id) in vocab { p[id] = w.compactMap { back[$0] } }
        for a in (j["added_tokens"] as? [[String: Any]]) ?? [] {
            if let id = a["id"] as? Int, let s = a["content"] as? String { p[id] = Array(s.utf8) }
        }
        pieces = p
        split = try NSRegularExpression(pattern: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    }

    func encode(_ text: String) -> [Int] {
        let s = text.precomposedStringWithCanonicalMapping as NSString
        var out: [Int] = []
        for m in split.matches(in: s as String, range: NSRange(location: 0, length: s.length)) {
            out += word(s.substring(with: m.range))
        }
        return out
    }

    private func word(_ w: String) -> [Int] {
        if let c = cache[w] { return c }
        var parts = w.utf8.map { String(toChar[Int($0)]) }
        while parts.count > 1 {
            var best = Int.max, at = -1
            for i in 0..<(parts.count - 1) {
                if let r = ranks[parts[i] + " " + parts[i + 1]], r < best { best = r; at = i }
            }
            if at < 0 { break }
            // merge every occurrence of this pair, left to right
            let a = parts[at], b = parts[at + 1]
            var merged: [String] = [], i = 0
            while i < parts.count {
                if i + 1 < parts.count, parts[i] == a, parts[i + 1] == b { merged.append(a + b); i += 2 } else { merged.append(parts[i]); i += 1 }
            }
            parts = merged
        }
        let ids = parts.map { vocab[$0] ?? 0 }
        cache[w] = ids
        return ids
    }

    func decode(_ ids: some Sequence<Int>) -> String {
        String(decoding: ids.flatMap { pieces[$0] ?? [] }, as: UTF8.self)
    }
}
