// Streaming loop around the speaker model and FluidAudio's speaker memory. FluidAudio's own loop only answers once a whole chunk
// (2.88 s) has been heard. This one also makes previews in between: the same model run on the part of the chunk heard so
// far, on a copy of the state, so a preview can never change a confirmed result.
import Accelerate
import FluidAudio
import Foundation

final class StreamingDiarizer {
    /// A preview is made after every `previewStep` new model frames (80 ms each) and leaves out the newest
    /// `previewHold`, which the model cannot judge yet without hearing what follows.
    static let previewStep = 8, previewHold = 4

    let config: Nemotron3Config
    private let model: DiarizerModel, updater: Nemotron3StateUpdater
    private var state: Nemotron3StreamingState
    private var mel = MelStream()
    private var emitted = 0       // confirmed output frames, 10 ms each
    private var nextPreview = StreamingDiarizer.previewStep   // in model frames heard

    init(model: DiarizerModel) {
        self.model = model; config = model.config
        updater = Nemotron3StateUpdater(config: config, silenceEmbedding: model.silenceEmbedding)
        state = Nemotron3StreamingState(config: config)
    }

    func reset() {
        state = Nemotron3StreamingState(config: config); mel = MelStream()
        emitted = 0; nextPreview = Self.previewStep
    }

    func append(_ samples: [Float]) { mel.append(samples) }

    /// Confirmed activity of the next chunk, or nil when it has not been heard completely.
    /// With `final`, whatever is left counts as complete.
    func confirmed(final: Bool) async throws -> [Float]? {
        mel.compute(final: final)
        let core = config.chunkLen * 8, hold = config.chunkRightContext * 8, left = mel.frames - mel.start
        guard final ? left > 0 : left >= core + hold else { return nil }
        let take = min(core, left), right = min(hold, left - take)
        var p = try await run(&state, frames: take + right, hold: (right + 7) / 8)
        mel.drop(take)
        if final { p = Array(p.prefix(max(0, mel.frames - emitted) * speakerSlots)) }
        emitted += p.count / speakerSlots
        return p
    }

    /// Tentative activity of the frames after the last confirmed one, or nil when no preview is due.
    func preview() async throws -> [Float]? {
        let heard = mel.frames / 8, k = min((mel.frames - mel.start) / 8, config.chunkEncFrames)
        guard heard >= nextPreview else { return nil }
        nextPreview = (heard / Self.previewStep + 1) * Self.previewStep
        guard k > Self.previewHold else { return nil }
        var copy = state
        // The updater leaves out held-back frames only when the chunk is full.
        return Array(try await run(&copy, frames: k * 8, hold: 0).prefix((k - Self.previewHold) * 8 * speakerSlots))
    }

    private func run(_ s: inout Nemotron3StreamingState, frames: Int, hold: Int) async throws -> [Float] {
        let o = try await model.run(chunk: mel.features(frames, padTo: config.chunkMelFrames), chunkLength: frames, state: s)
        return try updater.update(state: &s, chunkEmbeddings: o.chunkEmbeddings, chunkEncLength: o.chunkLength,
                                  predictions: o.predictions, highResPredictions: o.highResPredictions, lc: 0, rc: hold).probabilities
    }
}

/// Mel frames (10 ms) as the audio comes in, equal to computing them over the whole recording at once.
private struct MelStream {
    private let mel = AudioMelSpectrogram(preemph: 0)   // pre-emphasis is applied in `append`
    private let hop = 160, half = 256, window = 400, bins = 128
    private var audio = [Float](repeating: 0, count: 256)   // half a window of silence before the recording
    private var last: Float = 0, received = 0
    private var cache: [Float] = []
    /// Frames computed so far, and the first one still kept.
    private(set) var frames = 0, start = 0

    mutating func append(_ x: [Float]) {
        audio.reserveCapacity(audio.count + x.count)
        // vDSP as in FluidAudio: rounding differently here would change the results slightly.
        guard let end = x.last else { return }
        audio += vDSP.add(multiplication: ([last] + x.dropLast(), -AudioMelSpectrogram.defaultPreemph), x)
        last = end
        received += x.count
    }

    /// Adds every frame whose window has been heard completely; with `final` also the last ones, padded with silence.
    mutating func compute(final: Bool) {
        let total = final ? (received > 0 ? 1 + (received + 2 * half - window) / hop : 0) : (received >= half ? (received - half) / hop + 1 : 0)
        let n = total - frames
        guard n > 0 else { return }
        // `audio` starts at the window of frame number `frames`.
        let need = (n - 1) * hop + 2 * half
        if audio.count < need { audio += [Float](repeating: 0, count: need - audio.count) }
        cache += mel.computeFlatTransposed(audio: Array(audio[0..<need]), paddingMode: .prePadded, expectedFrameCount: n).mel[0..<(n * bins)]
        audio.removeFirst(min(n * hop, audio.count))
        frames = total
    }

    func features(_ n: Int, padTo m: Int) -> [Float] { Array(cache[0..<(n * bins)]) + [Float](repeating: 0, count: (m - n) * bins) }
    mutating func drop(_ n: Int) { cache.removeFirst(n * bins); start += n }
}
