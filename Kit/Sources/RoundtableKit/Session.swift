// UI state for a live session. Files and the microphone take the same path: audio reaches the models only as it is
// heard. Three clocks: `playhead` is now, `frontier` is how far the diarizer has got, `lit` is the moment the seats show.
import AVFoundation
import Combine
import CoreML
import Foundation

@MainActor
public final class RoundtableSession: ObservableObject {
    public enum Source: Equatable { case none, file(String), microphone }

    @Published public private(set) var status = "正在加载模型…"
    @Published public private(set) var asrStatus = "语音识别：正在加载…"
    @Published public private(set) var ready = false
    @Published public private(set) var asrReady = false
    @Published public private(set) var running = false
    @Published public private(set) var source: Source = .none
    @Published public var names: [String] = (1...speakerSlots).map { "发言人 \($0)" }
    /// [frames * 8], 10 ms per frame.
    @Published public private(set) var activity: [Float] = []
    /// Seconds of audio heard so far.
    @Published public private(set) var playhead: Double = 0
    /// Seconds each slot has spoken, up to `lit`.
    @Published public private(set) var talkTime = [Double](repeating: 0, count: speakerSlots)
    /// In order of start time; a transcript keeps changing until its utterance is closed.
    @Published public private(set) var utterances: [Utterance] = []
    /// Words already recognised whose speaker is not known yet.
    @Published public private(set) var pending: Transcript?

    private var engine: DiarizerEngine?, asr: Transcriber?
    private var work: Task<Void, Never>?, asrWork: Task<Void, Never>?
    private var ticker: AnyCancellable?
    private var player: AVAudioPlayer?
    private var mic: AVAudioEngine?
    private var countedFrames = 0
    private var cutter = UtteranceCutter()
    private var queue: [Utterance] = []
    /// 16 kHz audio heard so far; the first sample is number `offset` of the stream.
    private var heardAudio: [Float] = [], offset = 0
    private var partialEnd = 0.0
    private var runID = 0
    /// Test log: (seconds of audio heard, event).
    public private(set) var log: [String] = []

    public init() {}

    public var latency: Double { engine?.latencySeconds ?? 0 }
    public var frontier: Double { Double(activity.count / speakerSlots) / 100 }
    public var lit: Double { running ? max(0, min(frontier, playhead - latency - 0.15)) : frontier }
    public var heard: [Int] { (0..<speakerSlots).filter { talkTime[$0] >= 0.2 } }
    public func language(_ slot: Int) -> String? {
        utterances.last { $0.speaker == slot && !($0.transcript?.language ?? "").isEmpty }.map { languageLabel($0.transcript!.language) }
    }
    public func level(_ slot: Int) -> Float {
        guard running else { return 0 }
        let end = Int(lit * 100), start = max(0, end - 8)
        guard end > start else { return 0 }
        return (start..<end).reduce(Float(0)) { $0 + activity[$1 * speakerSlots + slot] } / Float(end - start)
    }

    // MARK: models

    public func load(preset: String, directory: URL, units: MLComputeUnits) async {
        guard engine == nil else { return }
        do {
            engine = try await DiarizerEngine(preset: preset, directory: directory, units: units)
            ready = true; status = "说话人模型已就绪"
        } catch { status = "模型加载失败：\(error.localizedDescription)" }
    }

    public func loadRecognizer(directory: URL) async {
        guard asr == nil else { return }
        do {
            let t = Date(), a = try await Transcriber(directory: directory)
            _ = try await a.transcribe([Float](repeating: 0, count: 16000))   // first call is slow
            asr = a; asrReady = true
            asrStatus = String(format: "语音识别已就绪（加载 %.0f 秒）", Date().timeIntervalSince(t))
        } catch { asrStatus = "语音识别加载失败：\(error)" }
    }

    // MARK: live input

    private func begin(_ s: Source) -> Int {
        stop()
        source = s; activity = []; playhead = 0; countedFrames = 0; partialEnd = 0; log = []
        talkTime = [Double](repeating: 0, count: speakerSlots)
        utterances = []; queue = []; heardAudio = []; offset = 0; cutter = UtteranceCutter(); pending = nil
        running = true
        return runID
    }

    public func stop() {
        runID += 1
        work?.cancel(); work = nil
        asrWork = nil
        ticker = nil
        player?.stop(); player = nil
        if let mic { mic.inputNode.removeTap(onBus: 0); mic.stop() }
        mic = nil
        pending = nil
        running = false
    }

    private func fail(_ e: Error) { stop(); status = "出错：\(e.localizedDescription)" }

    /// Runs the diarizer over audio pieces in the order they were heard. The last piece is marked final.
    private func consume(_ stream: AsyncStream<(samples: [Float], final: Bool)>, run: Int) {
        guard let engine else { return }
        work = Task {
            do {
                await engine.reset()
                for await piece in stream {
                    if runID != run { return }
                    heardAudio += piece.samples
                    if heardAudio.count > 120 * 16000 { heardAudio.removeFirst(60 * 16000); offset += 60 * 16000 }
                    pump()
                    let fresh = try await engine.feed(piece.samples, final: piece.final)
                    if runID != run { return }
                    if !fresh.isEmpty || piece.final { track(fresh, final: piece.final) }
                    if piece.final { running = false; count(); pending = nil; status = "播放结束"; pump() }
                }
            } catch { if runID == run { fail(error) } }
        }
    }

    public func play(_ url: URL) {
        guard ready else { return }
        let run = begin(.file(url.lastPathComponent))
        Task {
            do {
                let samples = try await Task.detached { try loadSamples(url) }.value
                guard runID == run else { return }
                guard !samples.isEmpty else { throw RoundtableError("音频是空的") }
                #if os(iOS)
                try AVAudioSession.sharedInstance().setCategory(.playback)
                try AVAudioSession.sharedInstance().setActive(true)
                #endif
                let p = try AVAudioPlayer(contentsOf: url)
                let (stream, push) = AsyncStream<(samples: [Float], final: Bool)>.makeStream()
                consume(stream, run: run)
                guard p.play() else { throw RoundtableError("无法播放") }
                player = p
                status = String(format: "边播边识别，座位灯光晚约 %.1f 秒", latency)
                var fed = 0
                tick { [weak self] in
                    guard let self, let p = self.player else { return }
                    // Only what has already been played goes to the models.
                    let done = !p.isPlaying
                    let upTo = done ? samples.count : min(samples.count, Int(p.currentTime * 16000))
                    self.playhead = Double(upTo) / 16000
                    if upTo - fed >= 1600 || done {
                        push.yield((Array(samples[fed..<max(fed, upTo)]), done)); fed = max(fed, upTo)
                        if done { push.finish(); self.player = nil; self.ticker = nil }
                    }
                }
            } catch { if runID == run { fail(error) } }
        }
    }

    public func listen() async {
        guard ready else { return }
        guard await AVCaptureDevice.requestAccess(for: .audio) else { status = "没有麦克风权限"; return }
        let run = begin(.microphone)
        do {
            #if os(iOS)
            try AVAudioSession.sharedInstance().setCategory(.record, mode: .measurement)
            try AVAudioSession.sharedInstance().setActive(true)
            #endif
            let recorder = AVAudioEngine()
            let format = recorder.inputNode.outputFormat(forBus: 0)
            guard format.sampleRate > 0 else { throw RoundtableError("没有可用的麦克风") }
            let rs = try Resampler(from: format)
            let (stream, push) = AsyncStream<(samples: [Float], final: Bool)>.makeStream()
            recorder.inputNode.installTap(onBus: 0, bufferSize: 4800, format: format) { buffer, _ in
                if let s = try? rs.convert(buffer), !s.isEmpty { push.yield((s, false)) }
            }
            try recorder.start()
            mic = recorder
            status = String(format: "正在听，座位灯光晚约 %.1f 秒", latency)
            consume(stream, run: run)
            var last = Date()
            tick { [weak self] in
                guard let self else { return }
                // Smooth clock that stays on the audio actually received.
                let now = Date(), real = Double(self.offset + self.heardAudio.count) / 16000
                self.playhead = min(real + 0.1, max(real - 0.3, self.playhead + now.timeIntervalSince(last))); last = now
            }
        } catch { fail(error) }
    }

    // MARK: results

    private func note(_ s: String) { log.append(String(format: "%6.2f  ", playhead) + s) }

    private func track(_ fresh: [Float], final: Bool) {
        let before = frontier
        activity += fresh
        for u in cutter.feed(fresh, final: final) {
            if let i = utterances.firstIndex(where: { $0.id == u.id }) {
                let old = utterances[i].transcript
                utterances[i] = u; utterances[i].transcript = old
            } else {
                var new = u
                // Words heard before the speaker was known move to whoever turns out to be speaking.
                if let p = pending, u.start >= before - 0.6 { new.transcript = p; pending = nil }
                utterances.append(new); utterances.sort { ($0.start, $0.id) < ($1.start, $1.id) }
                note("speaker \(u.speaker + 1) appears, spoke at \(u.start)")
            }
            if u.closed { queue.append(u) }
        }
        pending = nil
        pump()
    }

    private func clip(_ from: Double, _ to: Double) -> [Float] {
        let lo = max(0, Int(from * 16000) - offset), hi = min(heardAudio.count, Int(to * 16000) - offset)
        return lo < hi ? Array(heardAudio[lo..<hi]) : []
    }

    /// Where to start listening for an utterance: the diarizer often marks a voice a little late, so take up to a second
    /// more, but never audio that belongs to somebody else.
    private func lead(_ u: Utterance) -> Double {
        let before = utterances.filter { $0.id != u.id && $0.start < u.start }.map(\.end).max() ?? 0
        return before > u.start - 0.1 ? u.start - 0.1 : max(before, u.start - 1)
    }

    /// 20 ms frames that contain sound: above a quiet-room level and not far below the loudest parts.
    private func loudFrames(_ x: [Float]) -> [Bool] {
        let level = stride(from: 0, to: max(0, x.count - 319), by: 320).map { i in
            (x[i..<(i + 320)].reduce(Float(0)) { $0 + $1 * $1 } / 320).squareRoot()
        }
        guard !level.isEmpty else { return [] }
        let floor = max(0.005, level.sorted()[level.count * 9 / 10] * 0.12)
        return level.map { $0 > floor }
    }

    /// Start of the speech that follows the first pause (0.3 s or more) after `from`, if any.
    private func speechAfterPause(from: Double, to now: Double) -> Double? {
        var quiet = 0
        for (i, on) in loudFrames(clip(from, now)).enumerated() {
            if on, quiet >= 15 { return from + Double(i) * 0.02 - 0.1 }
            quiet = on ? 0 : quiet + 1
        }
        return nil
    }

    /// One recognition at a time: finished utterances first, otherwise whatever is being said right now.
    private func pump() {
        guard asrWork == nil, let asr else { return }
        let run = runID, now = Double(offset + heardAudio.count) / 16000
        let target: Int?, samples: [Float], draft: [Int], closing: Bool
        if !queue.isEmpty {
            let u = queue.removeFirst()
            target = u.id; closing = true
            samples = clip(lead(u), u.end + 0.1)
            draft = utterances.first { $0.id == u.id }?.transcript?.tokens ?? []
        } else {
            guard running, now - partialEnd >= 0.4 else { return }
            closing = false
            let current = utterances.last { !$0.closed && frontier - $0.end < 0.35 }
            // After a pause it may be somebody else, so those words wait until the diarizer has decided.
            let next = current.flatMap { speechAfterPause(from: max($0.start, $0.end - 0.5), to: now) }
            if let u = current, next == nil {
                target = u.id; samples = clip(lead(u), now); draft = u.transcript?.tokens ?? []
            } else {
                let known = utterances.map(\.end).max() ?? 0
                target = nil; samples = clip(next ?? max(known, frontier - 3), now); draft = pending?.tokens ?? []
            }
            partialEnd = now
            guard samples.count > 8000, loudFrames(samples).filter({ $0 }).count >= 15 else { return }
        }
        let frontierThen = frontier
        asrWork = Task {
            let result = try? await asr.transcribe(samples, draft: draft)
            guard runID == run else { return }
            asrWork = nil
            if let result {
                if let target {
                    if let i = utterances.firstIndex(where: { $0.id == target }), closing || !utterances[i].closed {
                        utterances[i].transcript = result
                        note("\(closing ? "final" : "part ") #\(utterances[i].speaker + 1) \(Int(result.ms)) ms [\(languageLabel(result.language))] \(result.text)")
                    }
                } else if frontier == frontierThen, !result.text.isEmpty {
                    pending = result
                    note("part  #? \(Int(result.ms)) ms [\(languageLabel(result.language))] \(result.text)")
                }
            }
            pump()
        }
    }

    private func tick(_ step: @escaping () -> Void) {
        ticker = Timer.publish(every: 1.0 / 30, on: .main, in: .common).autoconnect().sink { [weak self] _ in step(); self?.count() }
    }

    private func count() {
        let end = min(Int(lit * 100), activity.count / speakerSlots)
        guard end > countedFrames else { return }
        var t = talkTime
        for f in countedFrames..<end { for s in 0..<speakerSlots where activity[f * speakerSlots + s] > 0.5 { t[s] += 0.01 } }
        talkTime = t; countedFrames = end
    }
}
