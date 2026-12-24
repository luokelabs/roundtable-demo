// Owns the diarizer (not thread-safe) and turns 16 kHz mono audio into per-speaker activity.
import AVFoundation
import FluidAudio
import Foundation

public let speakerSlots = 8
/// One activity frame covers 10 ms.
public let framesPerSecond = 100

public struct SpeakerSegment: Codable, Sendable {
    public let speaker: Int
    public let start: Float
    public let end: Float
}

public struct RoundtableError: LocalizedError {
    public let errorDescription: String?
    public init(_ s: String) { errorDescription = s }
}

public actor DiarizerEngine {
    /// How far the confirmed results, and the previews, can be behind the audio.
    public nonisolated let latencySeconds: Double, previewLatencySeconds: Double
    private let diarizer: StreamingDiarizer
    /// Wall time of each `feed` call that completed chunks, in ms per chunk, and of each preview.
    public private(set) var chunkMs: [Double] = [], previewMs: [Double] = []

    public struct Update: Sendable {
        /// New confirmed activity, [frames * 8]; final.
        public var activity: [Float] = []
        /// Tentative activity of all frames after the confirmed ones, [frames * 8]; replaces the previous preview.
        /// nil: no new one was due, so the previous one still stands (less what has been confirmed since).
        public var preview: [Float]?
    }

    /// `directory` holds the Core AI model next to its .bin files, see `DiarizerModel`.
    public init(directory: URL) async throws {
        diarizer = StreamingDiarizer(model: try await DiarizerModel(directory: directory))
        latencySeconds = diarizer.config.latencySeconds
        previewLatencySeconds = Double(StreamingDiarizer.previewStep + StreamingDiarizer.previewHold) * 0.08
    }

    /// Testing: off gives only confirmed results.
    public func setPreviews(_ on: Bool) { previews = on }
    private var previews = true

    // The model runs asynchronously, so without this a new recording could reset the diarizer in the middle of a call.
    private var busy = false, waiting: [CheckedContinuation<Void, Never>] = []
    private func enter() async { if busy { await withCheckedContinuation { waiting.append($0) } } else { busy = true } }
    private func leave() { if waiting.isEmpty { busy = false } else { waiting.removeFirst().resume() } }

    public func reset() async {
        await enter(); defer { leave() }
        diarizer.reset(); chunkMs = []; previewMs = []
    }

    public func feed(_ samples: [Float], final: Bool = false) async throws -> Update {
        await enter(); defer { leave() }
        var t = DispatchTime.now().uptimeNanoseconds, chunks = 0
        func lap() -> Double { let n = DispatchTime.now().uptimeNanoseconds; defer { t = n }; return Double(n - t) / 1e6 }
        var u = Update()
        diarizer.append(samples)
        while let p = try await diarizer.confirmed(final: final) { u.activity += p; chunks += 1 }
        let ms = lap()
        if chunks > 0 { chunkMs += Array(repeating: ms / Double(chunks), count: chunks) }
        if final { u.preview = [] } else if previews, let p = try await diarizer.preview() { u.preview = p; previewMs.append(lap()) }
        return u
    }

    public static func segments(_ probabilities: [Float]) -> [SpeakerSegment] {
        Nemotron3Diarizer.segments(probabilities: probabilities, frameCount: probabilities.count / speakerSlots)
            .map { SpeakerSegment(speaker: $0.speakerIndex, start: $0.startSeconds, end: $0.endSeconds) }
    }
}

public let modelFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!

/// Streaming converter to 16 kHz mono; keeps its resampler state between buffers.
public final class Resampler: @unchecked Sendable {
    private let converter: AVAudioConverter
    public init(from format: AVAudioFormat) throws {
        guard let c = AVAudioConverter(from: format, to: modelFormat) else { throw RoundtableError("Unsupported audio format") }
        converter = c
    }
    public func convert(_ input: AVAudioPCMBuffer?) throws -> [Float] {
        let inRate = converter.inputFormat.sampleRate
        let cap = AVAudioFrameCount(Double(input?.frameLength ?? 0) * 16000 / inRate) + 1024
        guard let out = AVAudioPCMBuffer(pcmFormat: modelFormat, frameCapacity: cap) else { return [] }
        var pending = input
        var err: NSError?
        let status = converter.convert(to: out, error: &err) { _, s in
            if let b = pending { pending = nil; s.pointee = .haveData; return b }
            s.pointee = input == nil ? .endOfStream : .noDataNow
            return nil
        }
        if status == .error { throw err ?? RoundtableError("Audio conversion failed") }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }
}

public func loadSamples(_ url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url)
    let rs = try Resampler(from: file.processingFormat)
    var out: [Float] = []
    while file.framePosition < file.length {
        guard let b = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 65536) else { break }
        try file.read(into: b)
        if b.frameLength == 0 { break }
        out += try rs.convert(b)
    }
    return out + (try rs.convert(nil))
}
