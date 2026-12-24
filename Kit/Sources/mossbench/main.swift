// Mac test for MOSS + voices: mossbench <model dir> <audio> <out.json> [seconds per update, default 1] [window, default 120, ane 40] [hold, default 25] [ane]
// Feeds the file piece by piece as fast as the model goes and writes the final segments and the time of every update.
import Foundation
import RoundtableKit

let a = CommandLine.arguments
guard a.count >= 4 else { print("usage: mossbench <model dir> <audio> <out.json> [step] [window] [hold]"); exit(2) }
let t0 = Date(), moss = try await MossTranscriber(directory: URL(fileURLWithPath: a[1]), ane: CommandLine.arguments.contains("ane"), maxWindow: a.count > 5 ? Double(a[5])! : nil, hold: a.count > 6 ? Double(a[6])! : 25)
print(String(format: "load %.1f s", Date().timeIntervalSince(t0)))
let audio = try loadSamples(URL(fileURLWithPath: a[2])), step = Int((a.count > 4 ? Double(a[4])! : 1) * 16000)
_ = try await moss.update([Float](repeating: 0, count: 32000)); await moss.reset()      // first call is slow
struct Row: Codable { let t, ms, enc, window: Double; let calls, tokens, people, frozen: Int; let segments: [MossSegment] }
struct Out: Codable { let segments: [MossSegment]; let log: [Row] }
var log: [Row] = [], segs: [MossSegment] = []
for i in stride(from: 0, to: audio.count, by: step) {
    let end = min(i + step, audio.count), u = try await moss.update(Array(audio[i..<end]), final: end == audio.count)
    segs = u.segments
    log.append(Row(t: Double(end) / 16000, ms: u.ms, enc: u.encoderMs, window: u.window, calls: u.calls, tokens: u.tokens, people: Set(segs.compactMap(\.person)).count, frozen: u.frozen, segments: segs))
}
let ms = log.map(\.ms).sorted()
print(String(format: "audio %.0f s  updates %d  ms p50 %.0f p90 %.0f max %.0f  people %d", Double(audio.count) / 16000, ms.count, ms[ms.count / 2], ms[ms.count * 9 / 10], ms.last!, Set(segs.compactMap(\.person)).count))
for s in segs { print(String(format: "%6.1f-%6.1f  %@  %@  %@", s.start, s.end, s.person.map { "P\($0 + 1)" } ?? "?", s.label, s.text)) }
try JSONEncoder().encode(Out(segments: segs, log: log)).write(to: URL(fileURLWithPath: a[3]))
