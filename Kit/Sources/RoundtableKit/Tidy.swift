// Cleaning a transcript with Qwen3.5-0.8B (q35-tree/tidy2.py, GPU path): fillers, false starts and repeats out,
// numbers as digits. The few-shot prompt (prompt_v3.txt) has "{转写的文字}" replaced by the transcript, and the model
// continues to the end of the line.
//  - Prefix cache: the state after the fixed examples is computed once; each request only runs its own last lines.
//  - Draft: the clean text mostly copies the transcript, so the tokens after the latest place in the transcript where
//    the newest 3 / 2 / 1 output tokens occur are proposed and checked in one call. Greedy output is unchanged.
//    The DeltaNet state cannot be trimmed, so the draft runs on a saved state that is put back afterwards.
import Foundation
import MLX

public struct TidyResult: Sendable {
    public let text: String
    public let ms: Double          // whole cleaning step
    public let prefillMs: Double   // the transcript's lines of the prompt (after the cached prefix)
    public let tokens: Int, calls: Int, promptTokens: Int, cachedTokens: Int
}

public actor Tidier {
    private let tok: BPETokenizer
    private let model: Qwen35Small?        // GPU (MLX)
    private let tree: TreeModel?           // ANE (Core AI tree entries t2/t8 + prefill p64)
    private let template: String
    private let headIds: [Int]
    private var headState: Qwen35Small.State?
    private var headSnap: TreeModel.Snap?
    public let loadMs: Double
    public let onANE: Bool

    static let dmax = 7, chain = 8, nmax = 120

    /// The Core AI build under ane/ for this device. On the A16 the Neural Engine compiler rejects the fast prefill entry, and
    /// then the whole model silently runs on the GPU (18 s per cleanup, app killed), so those phones take a build with a
    /// slower prefill. Phones from the A17 Pro on keep the fast one. iPhone15,x: 14 Pro, 15 and 15 Plus (measured on a 15 Plus).
    static func build(in ane: URL) -> URL {
        let fast = ane.appendingPathComponent("lut4_c3p")
        #if os(iOS)
        var u = utsname(); uname(&u)
        let id = withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        guard id.hasPrefix("iPhone"), let major = Int(id.dropFirst(6).prefix { $0 != "," }), major <= 15 else { return fast }
        let a16 = ane.appendingPathComponent("lut4_c3p_a16")
        return FileManager.default.fileExists(atPath: a16.path) ? a16 : fast
        #else
        return fast
        #endif
    }

    /// `directory` holds tokenizer.json and prompt.txt, plus model.safetensors (GPU) or ane/ (ANE).
    public init(directory: URL, ane: Bool = false) async throws {
        let t0 = nowMs()
        tok = try BPETokenizer(url: directory.appendingPathComponent("tokenizer.json"))
        if ane {
            let d = directory.appendingPathComponent("ane")
            let build = Self.build(in: d)
            let emb = try NpyF16(d.appendingPathComponent("embed_tokens_fp16.npy"), cols: 1024)
            do { tree = try await TreeModel(dir: build, emb: emb, rows: Self.chain) } catch {
                // A stale Core AI compile cache (after a reinstall) fails the load: clear this app's own cache and recompile.
                #if os(iOS)
                for sd in [FileManager.SearchPathDirectory.cachesDirectory, .applicationSupportDirectory] {
                    if let u = FileManager.default.urls(for: sd, in: .userDomainMask).first { try? FileManager.default.removeItem(at: u.appendingPathComponent("coreai-cache")) }
                }
                tree = try await TreeModel(dir: build, emb: emb, rows: Self.chain)
                #else
                throw error
                #endif
            }
            model = nil
        } else {
            MLX.Memory.cacheLimit = 64 << 20          // the phone shares memory with two other models
            model = try Qwen35Small(url: directory.appendingPathComponent("model.safetensors"))
            tree = nil
        }
        onANE = ane
        template = try String(contentsOf: directory.appendingPathComponent("prompt.txt"), encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        // Cache up to the line break before the placeholder, so the cached tokens are the full prompt's first ones.
        let r = template.range(of: "{转写的文字}")!
        var head = String(template[..<r.lowerBound])
        head = String(head[...head.lastIndex(of: "\n")!])
        headIds = tok.encode(head)
        loadMs = nowMs() - t0
    }

    /// Runs the fixed examples once (also warms up the kernels).
    public func warm() async throws {
        if let model, headState == nil {
            model.reset(); _ = model.forward(headIds); headState = model.state
            model.state = headState!; _ = model.forward([headIds.last!])   // compile the 1-row shapes too
            model.state = headState!
        }
        if let tree, headSnap == nil { tree.reset(); _ = try await tree.feed(headIds); headSnap = tree.snapshot() }
    }

    /// Commits `ids` after the cached head (or from empty) and returns the argmax after the last one.
    private func start(_ ids: [Int], cached: Int) async throws -> Int {
        if let model {
            if cached > 0 { model.state = headState! } else { model.reset() }
            return model.forward(Array(ids[cached...])).last!
        }
        let tree = tree!
        if cached > 0 { tree.restore(headSnap!) } else { tree.reset() }
        return try await tree.feed(Array(ids[cached...]))
    }

    /// Runs `known` and `draft`; returns the argmax after the last known token and after each draft token. `known` is
    /// committed, except on an ANE build that commits afterwards: `settle` does it there.
    private func step(known: [Int], draft: [Int]) async throws -> [Int] {
        if let model {
            var pred = [model.forward(known).last!]
            if !draft.isEmpty { let saved = model.state; pred += model.forward(draft); model.state = saved }
            return pred
        }
        let tree = tree!
        let nodes = (known + draft).enumerated().map { TNode(tok: $0.element, parent: $0.offset - 1) }
        let lg = try await tree.run(nodes, commit: tree.lazy ? 0 : known.count)
        let k = known.count, pm = tree.e[tree.Ts.first { $0 >= nodes.count }!]!.head["pm"]
        return (k - 1 ..< k + draft.count).map { tree.argmax(lg, row: $0, pm: pm) }
    }

    /// `right`: the accepted draft tokens and the model's next token. Returns the tokens the next step has to run.
    private func settle(known: [Int], right: [Int]) throws -> [Int] {
        guard let tree, tree.lazy else { return right }
        try tree.accept(known.count + right.count - 1)
        return [right.last!]
    }

    /// `onStep` gets the text so far after every model call (for showing it grow).
    public func tidy(_ raw: String, onStep: (@Sendable (Int, String) -> Void)? = nil) async throws -> TidyResult {
        let t0 = nowMs()
        try await warm()
        // The recognizer mixes full-width punctuation into English text (help me， move on， Saturday。), which the
        // 4-bit ANE model copies or trips on: use ASCII punctuation when there is no CJK text.
        var raw = raw
        if !raw.unicodeScalars.contains(where: { (0x4E00...0x9FFF).contains($0.value) || (0x3040...0x30FF).contains($0.value) || (0xAC00...0xD7AF).contains($0.value) }) {
            for (a, b) in [("，", ", "), ("。", ". "), ("？", "? "), ("！", "! "), ("：", ": "), ("；", "; ")] { raw = raw.replacingOccurrences(of: a, with: b) }
            while raw.contains("  ") { raw = raw.replacingOccurrences(of: "  ", with: " ") }
            raw = raw.replacingOccurrences(of: " ,", with: ",").trimmingCharacters(in: .whitespaces)
        }
        let prompt = tok.encode(template.replacingOccurrences(of: "{转写的文字}", with: raw))
        let rawIds = tok.encode(raw)
        // tokens at the seam can differ: then no prefix reuse
        let cached = prompt.count > headIds.count && Array(prompt[..<headIds.count]) == headIds ? headIds.count : 0
        let tp = nowMs()
        let nxt = try await start(prompt, cached: cached)
        let prefillMs = nowMs() - tp
        var out = [nxt], known = [nxt], calls = 1
        // On half a sentence ("Um, I was like") the model can repeat itself without end: stop there and drop the repeat.
        let rawWords = Self.count(Self.words(raw).map(\.word)), limit = min(Self.nmax, rawIds.count + 24)
        var cut: String?
        while !done(out) && out.count < limit {
            let draft = propose(out, rawIds, min(Self.dmax, Self.chain - known.count))
            let pred = try await step(known: known, draft: draft)
            calls += 1
            var acc = 0
            while acc < draft.count && pred[acc] == draft[acc] { acc += 1 }
            let new = Array(draft[..<acc]) + [pred[acc]]
            out += new; known = try settle(known: known, right: new)
            let soFar = tok.decode(out).components(separatedBy: "\n")[0].trimmingCharacters(in: .whitespaces)
            let w = Self.words(soFar), extra = Self.extra(w, rawWords)
            if let i = w.indices.dropFirst().first(where: { extra[$0 - 1] && extra[$0] }) {
                cut = String(soFar[..<w[i - 1].start]).trimmingCharacters(in: CharacterSet(charactersIn: " ,;:-–—\"'“”‘’("))
                break
            }
            if !(extra.last ?? false) { onStep?(calls, soFar) }      // a possible repeat is not shown until it is settled
        }
        let text = cut ?? tok.decode(out).components(separatedBy: "\n")[0].trimmingCharacters(in: .whitespaces)
        return TidyResult(text: text, ms: nowMs() - t0, prefillMs: prefillMs, tokens: out.count, calls: calls,
                          promptTokens: prompt.count, cachedTokens: cached)
    }

    /// Words with letters only (numbers are rewritten, so they are not compared), lower case, with their positions.
    private static func words(_ s: String) -> [(word: String, start: String.Index)] {
        var r: [(word: String, start: String.Index)] = []
        s.enumerateSubstrings(in: s.startIndex..., options: .byWords) { w, range, _, _ in
            if let w, !w.contains(where: \.isNumber) { r.append((w.lowercased(), range.lowerBound)) }
        }
        return r
    }
    private static func count(_ w: [String]) -> [String: Int] { w.reduce(into: [:]) { $0[$1, default: 0] += 1 } }

    /// For each word: is it a repeat that the transcript does not have (used before, and now more often than there)?
    private static func extra(_ w: [(word: String, start: String.Index)], _ raw: [String: Int]) -> [Bool] {
        var seen: [String: Int] = [:]
        return w.map { x in seen[x.word, default: 0] += 1; return seen[x.word]! > max(1, raw[x.word] ?? 0) }
    }

    private func done(_ out: [Int]) -> Bool { tok.decode(out.suffix(8)).contains("\n") }

    private func propose(_ out: [Int], _ raw: [Int], _ n: Int) -> [Int] {
        guard n > 0 else { return [] }
        for src in [raw, Array(out.dropLast())] {
            for L in [3, 2, 1] where out.count >= L && src.count > L {
                let suf = Array(out.suffix(L))
                for i in stride(from: src.count - L, through: 0, by: -1) where i + L < src.count {   // latest match
                    if Array(src[i..<(i + L)]) == suf { return Array(src[(i + L)..<min(src.count, i + L + n)]) }
                }
            }
        }
        return []
    }

    /// Token check against a reference tokenizer (tests).
    public func encode(_ s: String) -> [Int] { tok.encode(s) }
}
