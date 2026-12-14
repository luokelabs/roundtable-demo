// Speech to text with automatic language detection. Without a forced language the model answers
// "language French<asr_text>Bonjour ...", which gives both the language and the words.
import CoreML
import Foundation

public struct Transcript: Codable, Equatable, Sendable {
    public let language: String   // English name as the model writes it; "" if it heard no speech
    public let text: String
    public let ms: Double
    /// Raw answer, to be passed back as the draft for a longer version of the same audio.
    public var tokens: [Int] = []
}

public actor Transcriber {
    /// Longer audio would not leave room for the answer in the 512-token KV cache.
    public static let maxSeconds = 18.0

    private let encoder: Encoder, decoder: Decoder, mel = LogMel()
    private let embed: UnsafePointer<Float16>
    private let vocab: [Int: [UInt8]]
    private let head = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]   // system (empty), user, <|audio_start|>
    private let tail = [151670, 151645, 198, 151644, 77091, 198]                    // <|audio_end|>, assistant
    private let eos: Set<Int> = [151643, 151645], asrText = 151704

    /// `directory` holds cai_q4m/, e17m.mlmodelc, embed.f16 and vocab.json.
    public init(directory: URL) async throws {
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 1)
        let fd = open(directory.appendingPathComponent("embed.f16").path, O_RDONLY)
        guard fd >= 0, let m = mmap(nil, 151936 * D * 2, PROT_READ, MAP_PRIVATE, fd, 0), m != MAP_FAILED else { throw RoundtableError("读不到词向量表") }
        close(fd)
        embed = UnsafePointer(m.assumingMemoryBound(to: Float16.self))
        let words = try JSONDecoder().decode([String: Int].self, from: Data(contentsOf: directory.appendingPathComponent("vocab.json")))
        // GPT-2 byte alphabet: printable bytes stand for themselves, the rest are shifted to U+0100 up.
        var byte: [Unicode.Scalar: UInt8] = [:], extra: UInt32 = 256
        for b in 0..<256 as Range<UInt32> {
            if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { byte[Unicode.Scalar(b)!] = UInt8(b) }
            else { byte[Unicode.Scalar(extra)!] = UInt8(b); extra += 1 }
        }
        vocab = Dictionary(uniqueKeysWithValues: words.map { w, id in (id, w.unicodeScalars.compactMap { byte[$0] }) })
        encoder = try Encoder(url: directory.appendingPathComponent("e17m.mlmodelc"), gpu: false)
        let dir = directory.appendingPathComponent("cai_q4m")
        do { decoder = try await Decoder(dir: dir, gpu: false) } catch {
            // A stale Core AI compile cache (after a reinstall) fails the load: clear this app's own cache and recompile.
            #if os(iOS)
            for d in [FileManager.SearchPathDirectory.cachesDirectory, .applicationSupportDirectory] {
                if let u = FileManager.default.urls(for: d, in: .userDomainMask).first { try? FileManager.default.removeItem(at: u.appendingPathComponent("coreai-cache")) }
            }
            #else
            throw error
            #endif
            decoder = try await Decoder(dir: dir, gpu: false)
        }
    }

    private func decode(_ ids: ArraySlice<Int>) -> String {
        String(decoding: ids.flatMap { vocab[$0] ?? [] }, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public func transcribe(_ samples: [Float], draft: [Int] = []) async throws -> Transcript {
        let t0 = nowMs()
        let x = Array(samples.prefix(Int(Self.maxSeconds * 16000)))
        let (m, frames) = mel(x)
        guard frames >= 10 else { return Transcript(language: "", text: "", ms: 0) }
        var audio: [Float16] = []
        for s in stride(from: 0, to: frames, by: 800) {           // 8 s encoder windows
            let n = min(800, frames - s), rest = n % 100
            var win = [Float16](repeating: 0, count: 128 * 800)
            for b in 0..<128 { for t in 0..<n { win[b * 800 + t] = Float16(m[b * frames + s + t]) } }
            // Three stride-2 convolutions over each 100-frame block: 13 tokens per full block.
            let valid = n / 100 * 13 + (rest == 0 ? 0 : (((rest - 1) / 2) / 2) / 2 + 1)
            audio += try win.withUnsafeBytes { try encoder.run(mel: Data($0), valid: valid) }
        }
        func rows(_ ids: [Int]) -> [Float16] { ids.flatMap { UnsafeBufferPointer(start: embed + $0 * D, count: D) } }
        let budget = 24 + Int(Double(x.count) / 16000 * 10)       // stops runaway repetition on noise
        let ids = try await decoder.generate(rows(head) + audio + rows(tail), E: embed, eos: eos, maxNew: budget, draft: draft)
        let ms = nowMs() - t0
        guard let cut = ids.firstIndex(of: asrText) else { return Transcript(language: "", text: decode(ids[...]), ms: ms, tokens: ids) }
        let lang = decode(ids[..<cut]).replacingOccurrences(of: "language", with: "").trimmingCharacters(in: .whitespaces)
        return Transcript(language: lang == "None" ? "" : lang, text: decode(ids[(cut + 1)...]), ms: ms, tokens: ids)
    }
}

private let languageNames: [String: String] = [
    "Chinese": "中文", "English": "英语", "Cantonese": "粤语", "Arabic": "阿拉伯语", "German": "德语", "French": "法语",
    "Spanish": "西班牙语", "Portuguese": "葡萄牙语", "Indonesian": "印尼语", "Italian": "意大利语", "Korean": "韩语", "Russian": "俄语",
    "Thai": "泰语", "Vietnamese": "越南语", "Japanese": "日语", "Turkish": "土耳其语", "Hindi": "印地语", "Malay": "马来语",
    "Dutch": "荷兰语", "Swedish": "瑞典语", "Danish": "丹麦语", "Finnish": "芬兰语", "Polish": "波兰语", "Czech": "捷克语",
    "Filipino": "菲律宾语", "Persian": "波斯语", "Greek": "希腊语", "Romanian": "罗马尼亚语", "Hungarian": "匈牙利语", "Macedonian": "马其顿语",
]
/// The model may name two languages ("Chinese,English") for mixed speech.
public func languageLabel(_ s: String) -> String {
    s.split(separator: ",").map { languageNames[$0.trimmingCharacters(in: .whitespaces)] ?? String($0) }.joined(separator: "/")
}
