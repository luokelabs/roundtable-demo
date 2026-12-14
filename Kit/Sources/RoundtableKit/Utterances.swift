// Cuts per-speaker activity into utterances to transcribe. Incremental: feed frames as they come.
import Foundation

public struct Utterance: Identifiable, Equatable, Sendable {
    public let id: Int
    public let speaker: Int
    public var start: Double
    public var end: Double
    /// No more audio will be added.
    public var closed = false
    public var transcript: Transcript?
}

public struct UtteranceCutter {
    private struct Open { var id: Int; var start: Int; var last: Int }
    private var open = [Open?](repeating: nil, count: speakerSlots)
    private var frame = 0, nextID = 0
    /// Same-speaker pauses up to this many frames stay in one utterance.
    private let gap = 35, minFrames = 25, maxFrames = 1400
    public init() {}

    /// Returns utterances that closed, then the ones still open (long enough to be worth showing).
    public mutating func feed(_ p: [Float], final: Bool = false) -> [Utterance] {
        var out: [Utterance] = []
        func make(_ o: Open, _ s: Int, _ closed: Bool) -> Utterance? {
            o.last - o.start + 1 < minFrames ? nil
                : Utterance(id: o.id, speaker: s, start: Double(o.start) / 100, end: Double(o.last + 1) / 100, closed: closed)
        }
        for f in 0..<(p.count / speakerSlots) {
            for s in 0..<speakerSlots {
                let on = p[f * speakerSlots + s] > 0.5
                if let o = open[s], frame - o.last > gap || o.last - o.start >= maxFrames {
                    if let u = make(o, s, true) { out.append(u) }
                    open[s] = nil
                }
                guard on else { continue }
                if open[s] == nil { open[s] = Open(id: nextID, start: frame, last: frame); nextID += 1 } else { open[s]!.last = frame }
            }
            frame += 1
        }
        for s in 0..<speakerSlots {
            guard let o = open[s], let u = make(o, s, final) else { continue }
            out.append(u)
            if final { open[s] = nil }
        }
        return out
    }
}
