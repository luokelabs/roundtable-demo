// rtbench alternatives <recognizer dir> <audio>...: one JSON line per file with the text, its segments and their alternatives.
// rtbench <model dir> <audio> [out.json]: streams a file through the engine, 0.1 s at a time.
// Also writes out.preview.json, what the seats showed first, and out.f32, the raw confirmed probabilities.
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
guard a.count >= 3 else { print("usage: rtbench <model dir> <audio> [out.json] [recognizer dir]"); exit(2) }
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

let t0 = now()
let engine = try await DiarizerEngine(directory: URL(fileURLWithPath: a[1]))
let loadS = now() - t0
let audio = try loadSamples(URL(fileURLWithPath: a[2]))
let t1 = now()
var probs: [Float] = []
var first: [Float] = [], waits: [Double] = []   // what was shown first for each frame, and how long after it was heard
for i in stride(from: 0, to: audio.count, by: 1600) {
    let end = min(i + 1600, audio.count)
    let u = try await engine.feed(Array(audio[i..<end]), final: end == audio.count)
    probs += u.activity
    let shown = probs + (u.preview ?? [])
    if shown.count > first.count {
        waits += stride(from: first.count / speakerSlots, to: shown.count / speakerSlots, by: 1).map { Double(end) / 16000 - Double($0) / 100 }
        first += shown[first.count...]
    }
}
let runS = now() - t1
let seconds = Double(audio.count) / 16000
let ms = await engine.chunkMs.sorted()
let segs = DiarizerEngine.segments(probs)
print(String(format: "load=%.1fs audio=%.1fs run=%.2fs speed=%.0fx chunk p50=%.1fms max=%.1fms chunks=%d speakers=%d segments=%d latency=%.2fs",
             loadS, seconds, runS, seconds / runS, ms[ms.count / 2], ms.last!, ms.count,
             Set(segs.map(\.speaker)).count, segs.count, engine.latencySeconds))
let early = await engine.previewMs.sorted(), w = waits.sorted(), changed = zip(probs, first).filter { ($0 > 0.5) != ($1 > 0.5) }.count
if !early.isEmpty {
    print(String(format: "previews=%d p50=%.1fms max=%.1fms shown after p50=%.2fs max=%.2fs changed later=%.2f%%", early.count, early[early.count / 2], early.last!,
                 w[w.count / 2], w.last!, 100 * Double(changed) / Double(probs.count)))
}
if a.count > 3 {
    let out = URL(fileURLWithPath: a[3]), base = out.deletingPathExtension()
    try JSONEncoder().encode(segs).write(to: out)
    try JSONEncoder().encode(DiarizerEngine.segments(first)).write(to: base.appendingPathExtension("preview.json"))
    try probs.withUnsafeBytes { try Data($0).write(to: base.appendingPathExtension("f32")) }
}
// Optional last argument: recognizer directory. Prints every utterance with its language and text.
if a.count > 4 {
    let t = now(); let asr = try await Transcriber(directory: URL(fileURLWithPath: a[4]))
    print(String(format: "asr load=%.1fs", now() - t))
    var cutter = UtteranceCutter(); var total = 0.0
    for u in cutter.feed(probs, final: true).filter(\.closed).sorted(by: { $0.start < $1.start }) {
        let r = try await asr.transcribe(Array(audio[max(0, Int(u.start * 16000) - 1600)..<min(audio.count, Int(u.end * 16000) + 1600)]))
        total += r.ms
        print(String(format: "%5.1f-%5.1f  #%d  %4.0f ms  [%@] %@", u.start, u.end, u.speaker + 1, r.ms, languageLabel(r.language), r.text))
    }
    print(String(format: "asr total %.1fs for %.1fs of audio", total / 1000, seconds))
}
