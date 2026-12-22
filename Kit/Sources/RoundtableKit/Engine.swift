// Owns the FluidAudio diarizer (not thread-safe) and turns 16 kHz mono audio into per-speaker activity.
import AVFoundation
import CoreML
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
    public nonisolated let latencySeconds: Double
    private let diarizer: Nemotron3Diarizer
    /// Wall time of each `feed` call that ran the model, in ms, and how many model chunks it covered.
    public private(set) var chunkMs: [Double] = []

    /// `directory` holds the preset's .mlmodelc next to its .bin files.
    public init(preset: String, directory: URL, units: MLComputeUnits) async throws {
        guard let config = Nemotron3Config.preset(named: preset) else { throw RoundtableError("Unknown preset \(preset)") }
        let models = try await Nemotron3Models.load(config: config, directory: directory, computeUnits: units)
        diarizer = Nemotron3Diarizer(config: config, models: models)
        latencySeconds = config.latencySeconds
    }

    public func reset() { diarizer.reset(); chunkMs = [] }

    /// Returns new activity probabilities, [frames * 8], for whatever chunks this audio completes.
    public func feed(_ samples: [Float], final: Bool = false) throws -> [Float] {
        let t0 = DispatchTime.now().uptimeNanoseconds
        if !samples.isEmpty { diarizer.appendAudio(samples) }
        var results = try diarizer.processBufferedAudio()
        if final { results += try diarizer.finishStream() }
        if !results.isEmpty {
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(results.count)
            chunkMs += Array(repeating: ms, count: results.count)
        }
        return results.flatMap { $0.probabilities }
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
