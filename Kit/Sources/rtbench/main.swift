// rtbench alternatives <recognizer dir> <audio>...: one JSON line per file with the text, its segments and their alternatives.
// rtbench <model dir> <preset> <all|ane|gpu|cpu> <audio> [out.json]: streams a file through the engine, 0.5 s at a time.
import CoreML
import Foundation
import RoundtableKit

let a = CommandLine.arguments
if a.count > 3, a[1] == "alternatives" {
    struct Line: Encodable { let file, language, text: String; let segments: [TranscriptSegment]; let ms, plainMs, draftMs: Double; let same, draftSame: Bool }
    let asr = try await Transcriber(directory: URL(fileURLWithPath: a[2]))
    _ = try await asr.transcribe([Float](repeating: 0, count: 16000), alternatives: .init())   // first call is slow
    let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    for f in a[3...] {
        let x = try loadSamples(URL(fileURLWithPath: f))
        // Also without alternatives, and with the answer as its own draft: the text must not change.
        let plain = try await asr.transcribe(x), r = try await asr.transcribe(x, alternatives: .init())
        let d = try await asr.transcribe(x, draft: r.tokens, alternatives: .init())
        let s = r.segments ?? []
        print(String(decoding: try enc.encode(Line(file: f, language: r.language, text: r.text, segments: s, ms: r.ms, plainMs: plain.ms, draftMs: d.ms,
            same: plain.tokens == r.tokens && s.map(\.text).joined() == r.text,
            draftSame: d.tokens == r.tokens && d.segments?.map(\.text) == s.map(\.text))), as: UTF8.self))
    }
    exit(0)
}
guard a.count >= 5 else { print("usage: rtbench <model dir> <preset> <all|ane|gpu|cpu> <audio> [out.json]"); exit(2) }
let units: MLComputeUnits = ["ane": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly][a[3]] ?? .all
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

let t0 = now()
let engine = try await DiarizerEngine(preset: a[2], directory: URL(fileURLWithPath: a[1]), units: units)
let loadS = now() - t0
for m in try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: a[1]), includingPropertiesForKeys: nil) where m.pathExtension == "mlmodelc" {
    print("placement \(m.lastPathComponent): \(await placement(m, units))")
}
let audio = try loadSamples(URL(fileURLWithPath: a[4]))
let t1 = now()
var probs: [Float] = []
for i in stride(from: 0, to: audio.count, by: 8000) {
    let end = min(i + 8000, audio.count)
    probs += try await engine.feed(Array(audio[i..<end]), final: end == audio.count)
}
let runS = now() - t1
let seconds = Double(audio.count) / 16000
let ms = await engine.chunkMs.sorted()
let segs = DiarizerEngine.segments(probs)
print(String(format: "%@ %@ load=%.1fs audio=%.1fs run=%.2fs speed=%.0fx chunk p50=%.1fms max=%.1fms chunks=%d speakers=%d segments=%d latency=%.2fs",
             a[2], a[3], loadS, seconds, runS, seconds / runS, ms[ms.count / 2], ms.last!, ms.count,
             Set(segs.map(\.speaker)).count, segs.count, engine.latencySeconds))
if a.count > 5 { try JSONEncoder().encode(segs).write(to: URL(fileURLWithPath: a[5])) }
// Optional 6th argument: recognizer directory. Prints every utterance with its language and text.
if a.count > 6 {
    let t = now(); let asr = try await Transcriber(directory: URL(fileURLWithPath: a[6]))
    print(String(format: "asr load=%.1fs", now() - t))
    var cutter = UtteranceCutter(); var total = 0.0
    for u in cutter.feed(probs, final: true).filter(\.closed).sorted(by: { $0.start < $1.start }) {
        let r = try await asr.transcribe(Array(audio[max(0, Int(u.start * 16000) - 1600)..<min(audio.count, Int(u.end * 16000) + 1600)]))
        total += r.ms
        print(String(format: "%5.1f-%5.1f  #%d  %4.0f ms  [%@] %@", u.start, u.end, u.speaker + 1, r.ms, languageLabel(r.language), r.text))
    }
    print(String(format: "asr total %.1fs for %.1fs of audio", total / 1000, seconds))
}
