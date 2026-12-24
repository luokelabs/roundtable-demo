// MOSS-Transcribe-Diarize (0.9B) on the GPU of a Mac or iPhone: one model writes who said what, "[start][S01]text[end]". Whisper-medium
// encoder and Qwen3-0.6B decoder, both in MLX (8-bit). Every update runs on all
// audio of the current window with the previous answer as the draft. MOSS often gives a returning speaker a new number, so
// People (Voice.swift) decides who it is by voice. That also lets the window move: after `maxWindow` seconds the finished part is
// frozen and MOSS starts afresh behind it, so updates do not get slower and there is no limit on the length.
import Foundation
import MLX
import NaturalLanguage
import Synchronization

/// Tokens of the answer format. Punctuation and the bracket of the next time are one token (".[", "?["), so an opening bracket has many ids.
enum Mark {
    static let digits = 15...24, dot = 13, close = 60, speaker = 42474      // "]", "[S"
    static func number(_ t: Int) -> Bool { digits.contains(t) || t == dot }
    /// A time that moved by a hair (the last digit, or the first decimal by one): the draft's digit is as good, and taking it saves a call.
    static func close(_ out: [Int], _ new: Int, _ old: Int) -> Bool {
        guard digits.contains(new), digits.contains(old), let x = out.last, out.count > 1 else { return false }
        return x == dot ? abs(new - old) == 1 : digits.contains(x) && out[out.count - 2] == dot
    }
}

/// The previous answer, proposed for verification. After a mismatch it goes on behind the nearest place in the draft that has the words
/// just written (sentences are often joined or split, with or without times between them), else where the last 24 tokens fit best
/// (edit distance). The last digit of the times is changed the way it came out before. Only speed depends on all this.
struct AlignedDraft {
    let g: [Int]
    private var j = 0, n = 0
    init(_ g: [Int]) { self.g = g }

    mutating func propose(_ out: [Int], _ count: Int) -> [Int] {
        j += out.count - n; n = out.count
        guard !g.isEmpty, count > 0 else { return [] }
        let k = min(8, out.count)
        if j > g.count || j < k || !zip(g[(j - k)..<j], out.suffix(k)).allSatisfy({ $0 == $1 || (Mark.digits.contains($0) && Mark.digits.contains($1)) }), !jump(out) { align(out) }
        guard j < g.count else { return [] }
        return Array(g[j..<min(g.count, j + count)])
    }

    /// Behind the words just written, the nearest place first and rather forward.
    private mutating func jump(_ out: [Int]) -> Bool {
        guard let x = out.last, !Mark.number(x) else { return false }
        var best = (score: -31, at: 0, length: 0)
        let lo = max(1, j - 40), hi = min(g.count, j + 80)
        guard lo <= hi else { return false }
        for p in lo...hi where g[p - 1] == x {
            var m = 1
            while m < 8, m < out.count, p - m > 0, g[p - m - 1] == out[out.count - m - 1] { m += 1 }
            let score = m * 12 - abs(p - j) - (p < j ? 6 : 0)
            if score > best.score { best = (score, p, m) }
        }
        guard best.length >= (x == Mark.close || x == Mark.speaker || x == 58 || x == 1457 ? 2 : 1) else { return false }
        j = best.at; return true
    }

    private mutating func align(_ out: [Int]) {
        let q = Array(out.suffix(24)), lo = min(g.count, max(0, j - q.count - 60)), hi = min(g.count, max(lo, j + 60)), w = Array(g[lo..<hi])
        var d = out.count > 24 || lo > 0 ? [Int](repeating: 0, count: w.count + 1) : Array(0...w.count)
        for (i, x) in q.enumerated() {
            var p = d[0]; d[0] = i + 1
            for c in 0..<w.count { let old = d[c + 1]; d[c + 1] = min(old + 1, d[c] + 1, p + (x == w[c] ? 0 : 1)); p = old }
        }
        let m = d.min()!
        j = d.indices.filter { d[$0] == m }.map { lo + $0 }.min { abs($0 - j) < abs($1 - j) }!
    }
}

public struct MossUpdate: Sendable {
    /// Everything since the start of the stream, in time order.
    public let segments: [MossSegment]
    /// How many of them no longer change.
    public let frozen: Int
    public let ms: Double, window: Double, encoderMs: Double, calls: Int, tokens: Int       // tokens: prompt + answer
}

public actor MossTranscriber {
    private static let chunk = 480_000, dim = 1024, audioID = 151671, verify = 64, budget = 60, near = 0.3, fresh = 6.0, most = 80
    private let head = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 151669]
    // The model's own instruction (transcribe; start time, speaker number, text, end time), in Chinese as it was trained.
    private let tail = [151670, 198, 14880, 44063, 111268, 46670, 61443, 17714, 108704, 3837, 73157, 104383, 58362, 23031, 71618, 26606, 20450, 111420, 33108, 104283, 17340, 72640, 9909, 58, 50, 15, 16, 60, 5373, 58, 50, 15, 17, 60, 5373, 58, 50, 15, 18, 60, 1940, 7552, 111749, 3837, 110644, 17714, 110019, 105761, 43815, 90395, 18493, 37474, 100072, 111066, 80565, 20450, 111420, 3837, 23031, 104542, 117932, 75882, 37474, 105761, 101121, 1773, 151645, 198, 151644, 77091, 198]
    private let eos: Set<Int> = [151643, 151645]
    private let mel = LogMel(bins: 80), gpu: (encoder: MossEncoder, decoder: MLXASRDecoder)?, ane: MossAne?, voice: VoicePrint, vocab: [Int: [UInt8]]
    private let maxWindow: Double, keepBack = 15.0, hold: Double

    private enum Rows { case gpu(MLXArray), ane([Float16]) }
    private var busy = false

    /// While true no more work goes to the GPU: the update under way fails.
    public nonisolated let paused = Mutex(false)

    private var audio: [Float] = [], base = 0            // audio from sample `base` of the stream: the current window
    private var chunkRows: [Rows] = [], stable = 0  // encoder rows of finished 30 s chunks, prompt rows whose KV stays valid
    private var draft: [Int] = [], lastTokens = 0, given = 0, kept = 0      // the draft's first tokens that stay: taken over from the window before (`handOver`), or after a change of mind (`update`)
    private var second: Second?          // the full window being written once more, see `rewrite`
    private var frozen: [MossSegment] = [], people: People
    private var prints: [String: [Float]] = [:]
    private var last: [MossSegment] = [], carried: [MossSegment] = []       // carried: what the window before this one had at its end
    private var reheard: [(start: Double, end: Double, text: String?)] = []      // finished runs heard once more on their own
    private var checked: [(start: Double, end: Double, language: NLLanguage, text: String)] = []      // finished lines whose language is certain, see `fixLanguage`
    private var aloneCalls = 0

    /// What was said more than `hold` seconds ago is kept as written, so an update writes only the newest part;
    /// before text is frozen for good it is written once more from the full window (`rewrite`), a little with every update.
    /// `directory` holds encoder.safetensors, decoder.safetensors, quant.json, vocab.json and speaker.mlmodelc.
    /// `ane`: the Neural Engine files instead (see MossAne) with a shorter window, see `cap` there.
    public init(directory: URL, ane useANE: Bool = false, maxWindow: Double? = nil, hold: Double = 25, speakers: Int = speakerSlots) async throws {
        self.maxWindow = maxWindow ?? (useANE ? 75 : 120); self.hold = hold; people = People(limit: speakers)
        if useANE { gpu = nil; ane = try await MossAne(directory: directory) } else {
            ane = nil
            let e = try MossEncoder(url: directory.appendingPathComponent("encoder.safetensors"))
            Memory.cacheLimit = 256 << 20
            gpu = (e, try MLXASRDecoder(url: directory.appendingPathComponent("decoder.safetensors"), cap: 4608))
        }
        voice = try VoicePrint(url: directory.appendingPathComponent("speaker.mlmodelc"))
        let words = try JSONDecoder().decode([String: Int].self, from: Data(contentsOf: directory.appendingPathComponent("vocab.json")))
        vocab = Dictionary(uniqueKeysWithValues: words.map { w, id in (id, w.unicodeScalars.compactMap { byteAlphabet[$0] }) })
    }

    /// The Neural Engine calls suspend, so a stopped stream may still be finishing its last update when the next one starts.
    private func waitTurn() async { while busy { try? await Task.sleep(for: .milliseconds(10)) } }

    public func reset() async { await waitTurn(); audio = []; base = 0; restartWindow(); frozen = []; people = People(limit: people.limit); prints = [:]; last = []; carried = []; reheard = []; checked = [] }
    private func restartWindow() { chunkRows = []; stable = 0; draft = []; lastTokens = 0; given = 0; kept = 0; second = nil }

    /// Adds audio and transcribes the window again. `final`: the stream has ended, decide everything.
    public func update(_ samples: [Float], final: Bool = false) async throws -> MossUpdate {
        await waitTurn(); busy = true; defer { busy = false }
        let t0 = nowMs()
        audio += samples
        let secs = Double(audio.count) / 16000
        var encMs = 0.0, calls = 0, tokens = 0
        aloneCalls = 0
        if audio.count >= 8000 {
            // Fast speech can fill the decoder's memory before the window is that long.
            let cap = ane?.cap ?? gpu!.decoder.cap, crowded = lastTokens > cap - 600
            // The fuller the decoder's memory while the window is still being written again, the more of that per update; at the very end the newest words wait.
            let heard = try hear(), full = !final && second != nil && lastTokens > cap - 100, budget = lastTokens > cap - 450 ? Self.budget * 3 / 2 : Self.budget
            encMs = heard.ms
            if !full {
                let keep = final ? given : max(given, kept, settled())
                let n = draft.count
                var changed = false
                var r = try await write(heard, last: draft, keep: keep, reuse: stable) { out, calls in
                    changed = !final && calls == Self.most && out.count < n - 40; return changed
                }
                calls = r.calls
                // MOSS now and then changes its mind about many lines at once, often for the worse. That long a wait is not worth it: the old
                // lines stay until the window is written again, only the newest words are added.
                if changed, !r.ended {
                    kept = max(keep, times(draft).prefix { $0.t <= secs - Self.fresh }.last { !$0.start }?.range.upperBound ?? 0)
                    r = try await write(heard, last: draft, keep: kept, reuse: heard.ids.count); calls += r.calls
                }
                stable = heard.stable; draft = stuck(r.ids).map { unstick(r.ids, at: $0, last: draft) } ?? r.ids
            }
            tokens = heard.ids.count + draft.count; lastTokens = tokens
            var segs = parse(draft)
            if !final, second == nil, crowded || secs > maxWindow { second = Second(heard: heard, last: draft, secs: secs, crowded: crowded, ids: Array(draft[..<min(given, draft.count)])) }
            try await fixScript(&segs, final: final)
            try await fixLanguage(&segs, budget: final ? .max : second != nil && lastTokens > cap - 450 ? 0 : budget - calls - aloneCalls, final: final)      // memory nearly full: the rewrite comes first
            if !final, second != nil { if aloneCalls == 0 || budget - calls - aloneCalls >= 12 { calls += try await rewrite(budget - calls - aloneCalls) } }
            if !final, let w = second, w.done {
                second = nil
                var whole = parse(w.ids)
                try await fixScript(&whole, final: false)
                try await fixLanguage(&whole, budget: max(Self.budget, budget - calls - aloneCalls), final: false, before: Double(base) / 16000 + w.secs - keepBack)      // these lines become final now
                if let cut = cutPoint(whole, and: segs, now: Double(base) / 16000 + w.secs, force: w.crowded || full) {
                    var done = whole.filter { $0.end <= cut + 0.001 }
                    let known = people.sums.count
                    people.assign(&done, settle: true, carried: carried) { self.print(of: $0) }
                    people.keepNumbers(&done, as: last, fixed: known)
                    frozen += done
                    carried = whole.filter { $0.end > cut + 0.001 }.compactMap { s in done.last { $0.label == s.label }.map { MossSegment(start: s.start, end: s.end, label: s.label, text: s.text, person: $0.person) } }
                    segs = segs.filter { $0.start >= cut - Self.near }
                    label(&segs, settle: false); last = segs          // still from the old window's audio
                    let drop = Int(cut * 16000) - base, written = draft
                    audio.removeFirst(max(0, min(drop, audio.count))); base += drop
                    restartWindow(); prints = [:]; handOver(w.ids, written, by: Double(drop) / 16000, upTo: w.secs - Double(drop) / 16000 - Self.fresh)
                } else { label(&segs, settle: false); last = segs }
            } else { label(&segs, settle: final); last = segs }
        }
        calls += aloneCalls
        return MossUpdate(segments: frozen + last, frozen: final ? frozen.count + last.count : frozen.count, ms: nowMs() - t0, window: secs, encoderMs: encMs, calls: calls, tokens: tokens)
    }

    /// After a language in Latin letters MOSS goes on in Latin letters, also for Japanese or Korean ("Konnichiwa"); heard alone, the same
    /// words come out right. So a finished run that does not read like a common Latin-letter language is heard once more by itself, and
    /// the new text is taken only if it is in another script.
    private func fixScript(_ s: inout [MossSegment], final: Bool) async throws {
        let now = Double(base + audio.count) / 16000
        var i = 0
        while i < s.count {
            let empty = Self.wordless(s[i].text)      // only dots: MOSS heard somebody but wrote nothing down
            if !empty, readsWell(s[i].text) { i += 1; continue }      // never heard together with others: several languages at once come out as one
            var e = i; while !empty, e + 1 < s.count, !Self.wordless(s[e + 1].text), !readsWell(s[e + 1].text), s[e + 1].label == s[i].label, s[e + 1].start - s[e].end < 1 { e += 1 }
            let run = s[i...e], from = run.first!.start, to = run.map(\.end).max()!, text = run.map(\.text).joined(separator: " ")
            defer { i += 1 }
            guard empty || readsOdd(text) else { i = e; continue }
            var new = reheard.first { min($0.end, to) - max($0.start, from) > 0.8 * max($0.end - $0.start, to - from) }
            if new == nil, final || to < now - 1, to - from >= 1, to - from <= 29 {
                new = (from, to, try await hearAlone(from, to, instead: empty ? nil : text)); reheard.append(new!)
                if let t = new!.text, let l = guessLanguage(t) { checked.append((from, to, l, t)) }      // should MOSS write it in another language later
            }
            guard let better = new?.text else { i = e; continue }
            s.replaceSubrange(i...e, with: [MossSegment(start: from, end: to, label: run.first!.label, text: better, person: nil)])
        }
    }

    /// With several languages in the window MOSS at times goes on in the wrong one or translates. Heard alone, the same words come out in
    /// their own language. So every finished line is heard once by itself, with its text as the draft: a few calls if the language is right. The new
    /// text is taken only if the language is another one, because alone it may have words of somebody who talked at the same time.
    /// The answer is remembered by time, for when the window is written again.
    private func fixLanguage(_ s: inout [MossSegment], budget: Int, final: Bool, before: Double = .infinity) async throws {
        let now = Double(base + audio.count) / 16000, start = aloneCalls
        // The same line, or its parts if it was split before.
        func known(_ x: MossSegment) -> (language: NLLanguage, text: String)? {
            if let c = checked.last(where: { min($0.end, x.end) - max($0.start, x.start) > 0.8 * max($0.end - $0.start, x.end - x.start) }) { return (c.language, c.text) }
            let parts = checked.filter { $0.start > x.start - Self.near && $0.end < x.end + Self.near }.sorted { $0.start < $1.start }
            guard let l = parts.first?.language, parts.allSatisfy({ $0.language == l }), zip(parts, parts.dropFirst()).allSatisfy({ $1.start > $0.end - Self.near }),
                  parts.reduce(0, { $0 + $1.end - $1.start }) > 0.8 * (x.end - x.start) else {
                // Where people talk at the same time, the times move by up to half a second when the window is written again.
                func shared(_ c: (start: Double, end: Double, language: NLLanguage, text: String)) -> Double { (min(c.end, x.end) - max(c.start, x.start)) / max(c.end - c.start, x.end - x.start) }
                return checked.max { shared($0) < shared($1) }.flatMap { shared($0) > 0.6 ? ($0.language, $0.text) : nil }
            }
            return (l, parts.map(\.text).joined(separator: " "))
        }
        // Lines that were one when they were heard, now written apart and in another language.
        for c in checked {
            let k = s.indices.filter { s[$0].start > c.start - Self.near && s[$0].end < c.end + Self.near }
            guard k.count > 1, k.last! - k.first! == k.count - 1, k.allSatisfy({ s[$0].label == s[k[0]].label }), k.reduce(0, { $0 + s[$1].end - s[$1].start }) > 0.8 * (c.end - c.start),
                  k.contains(where: { readsOdd(s[$0].text) || guessLanguage(s[$0].text).map { $0 != c.language } == true }) else { continue }
            s.replaceSubrange(k.first!...k.last!, with: [MossSegment(start: s[k[0]].start, end: s[k.last!].end, label: s[k[0]].label, text: c.text, person: s[k[0]].person)])
        }
        let open = s.indices.filter { i in let d = s[i].end - s[i].start; return d >= 1 && d <= 29 && s[i].end <= before && (final || s[i].end < now - 3) && known(s[i]) == nil }.compactMap { i in (guessLanguage(s[i].text) ?? (spelledOut(s[i].text) ? .undetermined : nil)).map { (i, $0) } }
        // What it overwrites in the decoder's memory has to be read again, so a few lines at a time.
        if final || before < .infinity || open.count >= 3 || open.first.map({ s[$0.0].end < now - 10 }) == true {
            for (i, old) in open {
                guard aloneCalls - start + 20 <= budget else { break }
                let r = try await language(of: s[i], written: old)
                checked.append((s[i].start, s[i].end, r.0, r.1))
            }
        }
        for i in s.indices {
            guard let k = known(s[i]) else { continue }
            let other = k.language != .undetermined && guessLanguage(s[i].text).map { $0 != k.language } ?? false
            guard other || spelledOut(s[i].text) && !spelledOut(k.text) else { continue }
            s[i] = MossSegment(start: s[i].start, end: s[i].end, label: s[i].label, text: k.text, person: s[i].person)
        }
    }

    /// The language of a line heard alone, and its text in that language.
    private func language(of x: MossSegment, written old: NLLanguage) async throws -> (NLLanguage, String) {
        let spelled = spelledOut(x.text)
        guard let r = try await alone(x.start, x.end, begun: !spelled, stop: { out, _ in
            guard !spelled else { return false }
            let t = self.words(out); return t.filter(\.isLetter).count >= 12 && guessLanguage(t) == old
        }) else { return (old, x.text) }
        if !r.ended { return (old, x.text) }
        let lines = texts(r.ids), all = lines.joined(separator: " ")
        if spelled { return spelledOut(all) || all.filter(\.isLetter).count < 4 ? (old, x.text) : (guessLanguage(all) ?? old, all) }
        guard let new = guessLanguage(all), new != old else { return (old, x.text) }
        if lines.contains(where: { guessLanguage($0) == old }) { return (old, x.text) }
        return (new, all)
    }

    /// The lines of an answer for one line. Alone MOSS at times leaves a time out; the words count all the same.
    private func texts(_ ids: [Int]) -> [String] {
        let lines = parse(ids).map(\.text)
        return lines.isEmpty ? [words(ids).split(separator: " ").joined(separator: " ")].filter { !$0.isEmpty } : lines
    }

    private func words(_ ids: [Int]) -> String {
        String(decoding: ids.flatMap { vocab[$0] ?? [] }, as: UTF8.self).replacingOccurrences(of: #"\[[S0-9.]*\]?"#, with: " ", options: .regularExpression)
    }

    private static func wordless(_ text: String) -> Bool { !text.contains { $0.isLetter || $0.isNumber } }

    private func hearAlone(_ from: Double, _ to: Double, instead old: String?) async throws -> String? {
        guard let r = try await alone(from, to)?.ids else { return nil }
        guard let old else { let new = texts(r).joined(separator: " "); return Self.wordless(new) ? nil : new }
        let new = texts(r).filter { otherScript($0) * 2 > $0.filter(\.isLetter).count }.joined(separator: " ")
        return otherScript(new) * 5 >= old.filter(\.isLetter).count ? new : nil      // a character stands for up to about 4 letters
    }

    /// These seconds without anything around them; the draft is what the window has there.
    /// `begun`: its start time and speaker number are given, MOSS writes from the first word on.
    private func alone(_ from: Double, _ to: Double, begun: Bool = false, stop: ([Int], Int) -> Bool = { _, _ in false }) async throws -> (ids: [Int], ended: Bool)? {
        let lo = max(0, Int((from - 0.1) * 16000) - base), hi = min(audio.count, Int((to + 0.1) * 16000) - base)
        guard hi - lo >= 16000 else { return nil }
        let saved = (audio, chunkRows, draft, second, given, kept, lastTokens)
        var before = rebase(draft, by: max(0, from - (begun ? 0.1 : 0) - Double(base) / 16000))
        if let end = times(before).last(where: { !$0.start && $0.t <= to - from + Self.near }) { before = Array(before[..<end.range.upperBound]) + [Mark.close] } else { before = [] }
        // The decoder keeps the window in its memory if it can, else the next update refills it.
        let rows = stable, aside = ane?.setAside() ?? true
        if ane == nil { gpu!.decoder.swap() }
        audio = Array(audio[lo..<hi]); restartWindow()
        defer {
            (audio, chunkRows, draft, second, given, kept, lastTokens) = saved; stable = aside ? rows : 0
            if ane == nil { gpu!.decoder.swap() } else if aside, !ane!.bringBack() { stable = 0 }
        }
        let r = try await write(try hear(), last: before, keep: begun ? times(before).first.map { $0.start ? $0.range.upperBound + 4 : 0 } ?? 0 : 0, reuse: 0, stop: stop)
        aloneCalls += r.calls
        return (stuck(r.ids).map { unstick(r.ids, at: $0, last: []) } ?? r.ids, r.ended || stuck(r.ids) != nil)
    }

    /// Works on a copy of the known people: the window is judged again with every update.
    private func label(_ segs: inout [MossSegment], settle: Bool) {
        var p = people
        p.assign(&segs, settle: settle, carried: carried) { self.print(of: $0) }
        p.keepNumbers(&segs, as: last, fixed: people.sums.count)
    }

    private func print(of pieces: [(Double, Double)]) -> [Float]? {
        let key = pieces.map { String(format: "%.1f-%.1f", $0.0, $0.1) }.joined(separator: ",")
        if let v = prints[key] { return v }
        var x: [Float] = []
        for (a, b) in pieces where x.count < 160_000 { let lo = max(0, Int(a * 16000) - base), hi = min(audio.count, Int(b * 16000) - base); if lo < hi { x += audio[lo..<hi] } }
        guard let v = voice(Array(x.prefix(160_000))) else { return nil }
        prints[key] = v; return v
    }

    /// The end of the last segment that nobody talks across, in either answer, and that leaves some context behind it (`now`: the end of `s`).
    private func cutPoint(_ s: [MossSegment], and live: [MossSegment], now: Double, force: Bool) -> Double? {
        let from = Double(base) / 16000
        let ok = s.map(\.end).filter { e in e - from >= 10 && s.allSatisfy { $0.end <= e || $0.start >= e - 0.001 } && live.allSatisfy { $0.end <= e + Self.near || $0.start >= e - Self.near } }
        return ok.filter { now - $0 >= keepBack }.max() ?? (force || now - from > maxWindow * 1.5 ? ok.max() ?? now : nil)
    }

    /// The times in an answer: where their digits are, the value, and whether a speaker number follows (a start) or not (an end).
    private func times(_ ids: [Int]) -> [(range: Range<Int>, t: Double, start: Bool)] {
        var r: [(range: Range<Int>, t: Double, start: Bool)] = [], i = 1
        while i < ids.count {
            guard Mark.digits.contains(ids[i]), vocab[ids[i - 1]]?.last == 0x5B else { i += 1; continue }      // "["
            var e = i; while e < ids.count, Mark.number(ids[e]) { e += 1 }
            if ids[i..<e].contains(Mark.dot), let t = Double(ids[i..<e].map { $0 == Mark.dot ? "." : String($0 - 15) }.joined()) {
                r.append((i..<e, t, e + 1 < ids.count && ids[e] == Mark.close && ids[e + 1] == Mark.speaker))
            }
            i = e
        }
        return r
    }

    /// What stays in the window after a cut was written with everything before it in view. Written again without that, MOSS may name people
    /// anew or go on in another language, so lines that ended before `limit` are taken over for good (`given`); the newest answer follows as draft.
    private func handOver(_ whole: [Int], _ live: [Int], by shift: Double, upTo limit: Double) {
        let old = rebase(whole, by: shift), new = rebase(live, by: shift), T = times(old).prefix { $0.t <= limit }
        guard let e = T.last(where: { !$0.start }), let s = T.last(where: { $0.start && $0.range.lowerBound < e.range.lowerBound }),
              let next = times(new).first(where: { $0.start && $0.t > s.t + Self.near }) else { draft = new; return }
        given = e.range.upperBound
        draft = old[..<given] + [1457] + new[next.range.lowerBound...]      // "]["
    }

    /// The part of an answer after the cut as a draft for the new window: times start from zero and speakers count from S01 again.
    private func rebase(_ ids: [Int], by shift: Double) -> [Int] {
        let T = times(ids)
        guard let first = T.firstIndex(where: { $0.start && $0.t >= shift - Self.near }) else { return [] }
        var out = [58], names: [Int: Int] = [:]
        for k in first..<T.count {
            out += String(format: "%.2f", max(0, T[k].t - shift)).unicodeScalars.map { $0 == "." ? Mark.dot : Int($0.value) - 48 + 15 }
            var i = T[k].range.upperBound; let end = k + 1 < T.count ? T[k + 1].range.lowerBound : ids.count
            if T[k].start, i + 3 < end, Mark.digits.contains(ids[i + 2]), Mark.digits.contains(ids[i + 3]) {      // "]", "[S", two digits
                let old = (ids[i + 2] - 15) * 10 + ids[i + 3] - 15, new = names[old] ?? names.count + 1; names[old] = new
                out += [Mark.close, Mark.speaker, 15 + new / 10, 15 + new % 10]; i += 4
            }
            out += ids[i..<end]
        }
        return out
    }

    /// Now and then MOSS gets stuck and writes " ..." line after line, or the same words within a line, until its memory is full.
    /// The line where that starts (the place of its start time), or nil.
    private func stuck(_ ids: [Int]) -> Int? {
        let T = times(ids), s = T.filter(\.start).map(\.range.lowerBound)
        guard let line0 = s.last else { return nil }
        if let t = T.last, t.start {        // a line without an end yet: 300 tokens, or 8 times the same and at least 40 tokens
            let x = ids[t.range.upperBound...]
            if x.count > 300 { return line0 }
            if x.count >= 40 {
                let r = Array(x.reversed())
                for period in 1...24 where r.count >= max(40, 8 * period) {
                    if (0..<(max(40, 8 * period) - period)).allSatisfy({ r[$0] == r[$0 + period] }) { return line0 }
                }
            }
        }
        guard s.count > 3 else { return nil }
        func line(_ k: Int) -> [Int] { ids[s[k]..<s[k + 1]].filter { !Mark.number($0) } }
        let x = line(s.count - 2); var k = s.count - 2
        while k > 0, line(k - 1) == x { k -= 1 }
        let words = x.contains { t in t != Mark.speaker && (vocab[t] ?? []).contains { $0 >= 0x80 || (0x41...0x5A).contains($0) || (0x61...0x7A).contains($0) } }
        return s.count - 1 - k >= (words ? 8 : 3) ? s[k] : nil
    }

    /// The answer up to where it got stuck, then what the last answer had from there on.
    private func unstick(_ ids: [Int], at i: Int, last draft: [Int]) -> [Int] {
        let T = times(ids), from = T.first { $0.range.lowerBound == i }!.t
        var out = Array(ids[..<(i - 1)])
        if let r = times(draft).first(where: { $0.start && $0.t >= from - 0.3 }) { out += [out.isEmpty ? 58 : 1457] + draft[r.range.lowerBound...] }
        else if !out.isEmpty { out.append(Mark.close) }
        return out
    }

    private func parse(_ ids: [Int]) -> [MossSegment] {
        let text = String(decoding: ids.flatMap { vocab[$0] ?? [] }, as: UTF8.self), from = Double(base) / 16000, t = text as NSString
        return Self.line.matches(in: text, range: NSRange(location: 0, length: t.length)).compactMap { m in
            guard let a = Double(t.substring(with: m.range(at: 1))), let b = Double(t.substring(with: m.range(at: 4))) else { return nil }
            let words = t.substring(with: m.range(at: 3)).trimmingCharacters(in: .whitespacesAndNewlines)
            return words.isEmpty ? nil : MossSegment(start: from + a, end: from + max(a, b), label: t.substring(with: m.range(at: 2)), text: words, person: nil)
        }
    }
    private static let line = try! NSRegularExpression(pattern: #"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]"#, options: .dotMatchesLineSeparators)

    // MARK: model

    private func encode(_ x: ArraySlice<Float>) throws -> Rows {
        let (m, frames) = mel(Array(x) + [Float](repeating: 0, count: Self.chunk - x.count)), valid = (x.count - 1) / 1280 + 1
        if let ane { return .ane(try ane.encode(mel: m, frames: frames, valid: valid)) }
        return .gpu(gpu!.encoder(mel: m, frames: frames, valid: valid))
    }

    private func embed(_ ids: [Int]) -> MLXArray {
        let i = MLXArray(ids.map(Int32.init)), h = gpu!.decoder.head
        return dequantized(h.w[i], scales: h.s[i], biases: h.b[i], groupSize: 64, bits: h.bits).reshaped(1, ids.count, Self.dim).asType(.float16)
    }

    /// The start of the last answer up to the last end time that is more than `hold` seconds old. Without this every update writes the
    /// whole window again, and each timestamp that comes out 0.01 s different costs a call.
    private func settled() -> Int {
        let limit = Double(audio.count) / 16000 - hold
        return times(draft).prefix { $0.t <= limit }.last { !$0.start }?.range.upperBound ?? 0
    }

    private func checkGPU() throws { if paused.withLock({ $0 }) { throw RoundtableError("MOSS is paused in the background") } }

    private struct Heard { let ids: [Int], pos: [Int], parts: [Rows], stable: Int, ms: Double }      // the prompt, where the audio rows go, how much of it stays

    private func hear() throws -> Heard {
        try checkGPU()
        let t0 = nowMs(), full = audio.count / Self.chunk
        while chunkRows.count < full { let c = chunkRows.count * Self.chunk; chunkRows.append(try encode(audio[c..<(c + Self.chunk)])) }
        var parts = chunkRows
        if audio.count > full * Self.chunk { parts.append(try encode(audio[(full * Self.chunk)...])) }
        let ms = nowMs() - t0, n = parts.reduce(0) { switch $1 { case .gpu(let a): $0 + a.dim(0); case .ane(let a): $0 + a.count / Self.dim } }
        // 12.5 audio rows per second, with the elapsed seconds written in digits every 5 s.
        var ids = head, pos: [Int] = [], used = 0
        for sec in stride(from: 5, through: Int(Double(n) / 12.5), by: 5) {
            let upTo = sec / 5 * 62
            while used < upTo { pos.append(ids.count); ids.append(Self.audioID); used += 1 }
            ids += String(sec).unicodeScalars.map { Int($0.value) - 48 + 15 }
        }
        while used < n { pos.append(ids.count); ids.append(Self.audioID); used += 1 }
        return Heard(ids: ids + tail, pos: pos, parts: parts, stable: full > 0 ? pos[full * 375 - 1] + 1 : 0, ms: ms)
    }

    /// Writes on behind the first `keep` tokens of the last answer (`last`, also the draft) until the end or until `stop` (answer so far, calls) says so.
    /// `reuse`: how much of prompt and kept tokens the decoder still has in its memory.
    private func write(_ x: Heard, last draft: [Int], keep: Int = 0, start: [Int]? = nil, reuse: Int, stop: ([Int], Int) -> Bool = { _, _ in false }) async throws -> (ids: [Int], calls: Int, ended: Bool) {
        let ids = x.ids, prefix = start ?? Array(draft[..<min(keep, draft.count)])
        func halt(_ out: [Int], _ calls: Int) -> Bool { stuck(out) != nil || stop(out, calls) }
        if let ane {
            return try await ane.generate(ids, audio: x.parts.flatMap { part -> [Float16] in if case .ane(let a) = part { return a }; return [] }, at: x.pos, prefix: prefix, reuse: reuse, draft: draft, eos: eos, stop: halt)
        }
        let decoder = gpu!.decoder, emb = embed(ids + prefix)
        emb[0, MLXArray(x.pos.map(Int32.init))] = concatenated(x.parts.compactMap { part -> MLXArray? in if case .gpu(let a) = part { return a }; return nil }, axis: 0)
        try checkGPU()
        var from = min(reuse, ids.count + prefix.count - 1)
        if x.stable > from { _ = decoder.forward(emb[0..., from..<x.stable, 0...], start: from, allRows: false); from = x.stable }
        var next = decoder.forward(emb[0..., from..., 0...], start: from, allRows: false)[0]
        var out = prefix, d = AlignedDraft(draft), calls = 0, wide = true
        let limit = decoder.cap - ids.count - Self.verify
        while !eos.contains(next), out.count < limit {
            out.append(next)
            try checkGPU()
            let guess = d.propose(out, (wide ? Self.verify : 8) - 1), am = decoder.forward(embed([next] + guess), start: ids.count + out.count - 1, allRows: !guess.isEmpty)
            calls += 1; next = am[0]
            var i = 0
            while i < guess.count, next == guess[i] || Mark.close(out, next, guess[i]), !eos.contains(next) { out.append(guess[i]); i += 1; next = am[i] }
            wide = i == guess.count || i >= 8
            if halt(out, calls) { return (out, calls, eos.contains(next)) }
        }
        return (out, calls, true)
    }

    private struct Second { let heard: Heard, last: [Int], secs: Double, crowded: Bool; var ids: [Int] = [], done = false }

    /// Settled text was written with little behind it; before it is frozen MOSS writes the full window once more from its start, which
    /// corrects a lot (mixed languages above all). In one go that can take hundreds of calls (14 s on an iPhone), so the window is kept as it
    /// is at that moment and every update does some of it after the newest words are written, up to about `budget` calls for both. Same audio, so
    /// the text is the same as in one go.
    private func rewrite(_ budget: Int) async throws -> Int {
        guard var w = second else { return 0 }
        // The draft: what is written so far, up to its last line that also starts in the old answer, then the old answer from there.
        var draft = w.last
        let old = times(w.last).filter(\.start)
        for t in times(w.ids).reversed() where t.start {
            guard let o = old.filter({ abs($0.t - t.t) <= Self.near }).min(by: { abs($0.t - t.t) < abs($1.t - t.t) }) else { continue }
            let head = w.ids[..<t.range.lowerBound] + w.last[o.range.lowerBound...]
            draft = Array(head); break
        }
        // Go on behind what is written: those tokens first, the draft behind them.
        let have = w.ids.count, reuse = min(stable, w.heard.stable), most = max(12, budget - (w.heard.ids.count + have - reuse) / 64)
        let r = try await write(w.heard, last: draft, start: w.ids, reuse: reuse) { out, calls in calls >= most && out.count > have }
        stable = reuse
        if let i = stuck(r.ids) { w.ids = unstick(r.ids, at: i, last: w.last); w.done = true } else { w.ids = r.ids; w.done = r.ended }
        second = w
        return r.calls
    }
}

/// MOSS does not say which language it heard, so it is read off the words (Apple's on-device recognizer); "" while there are too few
/// to tell. On growing pieces of the test sentences nothing was wrong from 10 letters on (shorter ones were, at times).
func writtenLanguage(_ text: String) -> String {
    guard let l = guessLanguage(text) else { return "" }
    return Locale(identifier: "en").localizedString(forLanguageCode: String(l.rawValue.prefix { $0 != "-" })) ?? ""
}

private func guessLanguage(_ text: String) -> NLLanguage? {
    // Chinese characters without kana or hangul are Chinese, however short, unless most of the words are in Latin letters.
    let han = text.unicodeScalars.filter { (0x4E00...0x9FFF).contains($0.value) }.count
    if han >= 2, !text.unicodeScalars.contains(where: { (0x3040...0x30FF).contains($0.value) || (0xAC00...0xD7AF).contains($0.value) }) {
        let words = text.split { !($0.isLetter && $0.isASCII) && $0 != "'" }.filter { $0.contains(where: \.isLetter) }.count
        if han >= words { return .simplifiedChinese }
    }
    guard otherScript(text) > 0 || text.filter(\.isLetter).count >= 10 else { return nil }
    let r = NLLanguageRecognizer(); r.processString(text)
    guard let (l, p) = r.languageHypotheses(withMaximum: 1).first, p >= 0.8 else { return nil }
    return l
}

/// "R i k o r d a t e", "お き か さ の": MOSS lost the words and writes letter by letter. Four in a row are enough, as one line often has both.
func spelledOut(_ text: String) -> Bool {
    var row = 0
    for w in text.split(separator: " ") where w.contains(where: \.isLetter) {
        row = w.filter(\.isLetter).count == 1 ? row + 1 : 0
        if row == 4 { return true }
    }
    return false
}

/// How many letters are not Latin ones (accents and all).
private func otherScript(_ text: String) -> Int { text.unicodeScalars.reduce(0) { $0 + ($1.properties.isAlphabetic && $1.value > 0x24F && !(0x1E00...0x1EFF).contains($1.value) ? 1 : 0) } }

/// Latin letters, enough of them, and none of the common languages: perhaps another script spelled out.
func readsOdd(_ text: String) -> Bool {
    guard otherScript(text) == 0, text.filter(\.isLetter).count >= 10 else { return false }
    guard let l = guessLanguage(text) else { return true }
    return ![.english, .french, .german, .spanish, .italian, .portuguese].contains(l)
}

/// Enough words to tell, and in one of the common languages or another script.
private func readsWell(_ text: String) -> Bool { guessLanguage(text) != nil && !readsOdd(text) }

/// GPT-2 byte alphabet: printable bytes stand for themselves, the rest are shifted to U+0100 up.
private let byteAlphabet: [Unicode.Scalar: UInt8] = {
    var byte: [Unicode.Scalar: UInt8] = [:], extra: UInt32 = 256
    for b in 0..<256 as Range<UInt32> {
        if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { byte[Unicode.Scalar(b)!] = UInt8(b) }
        else { byte[Unicode.Scalar(extra)!] = UInt8(b); extra += 1 }
    }
    return byte
}()
