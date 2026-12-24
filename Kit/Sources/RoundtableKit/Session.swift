// UI state for a live session. Files and the microphone take the same path: audio reaches the models only as it is
// heard. Clocks: `playhead` is now, `frontier` is how far the diarizer has confirmed, `lit` is the moment the seats show.
// Seats and lanes also use the diarizer's previews; utterances, transcripts and talk times only confirmed results.
import AVFoundation
import Combine
import Foundation
#if os(iOS)
import UIKit
#endif

@MainActor
public final class RoundtableSession: ObservableObject {
    /// Two ways to get from audio to who said what: diarizer + speech recognition, or MOSS (one model for both) + voices.
    public enum Pipeline: String, CaseIterable { case classic = "Nemotron + Qwen3-ASR", moss = "MOSS + voiceprint" }
    public enum Source: Equatable { case none, file(String), microphone, meeting }

    @Published public private(set) var status = "Loading models…"
    @Published public private(set) var asrStatus = "Speech recognition: loading…"
    @Published public private(set) var ready = false
    @Published public private(set) var asrReady = false
    @Published public private(set) var running = false {
        didSet {
            if !running { lights = SeatLights(); seats = [] }
            #if os(iOS)
            if pipeline == .moss { UIApplication.shared.isIdleTimerDisabled = running }       // a locked screen would end it
            #endif
        }
    }
    @Published public private(set) var source: Source = .none
    @Published public var names: [String] = (1...speakerSlots).map { "Speaker \($0)" }
    /// Confirmed, [frames * 8], 10 ms per frame.
    @Published public private(set) var activity: [Float] = []
    /// Tentative activity of the frames that follow `activity`; may still change.
    @Published public private(set) var preview: [Float] = []
    /// Seats shown as speaking: activity at `lit`, without the flicker.
    @Published public private(set) var seats: [Int] = []
    /// Seconds of audio heard so far.
    @Published public private(set) var playhead: Double = 0
    /// Seconds each slot has spoken, confirmed only.
    @Published public private(set) var talkTime = [Double](repeating: 0, count: speakerSlots)
    /// In order of start time; a transcript keeps changing until its utterance is closed.
    @Published public private(set) var utterances: [Utterance] = []
    /// Words already recognised whose speaker is not known yet.
    @Published public private(set) var pending: Transcript?

    @Published public private(set) var pipeline = Pipeline.classic
    @Published public private(set) var mossStatus = ""
    @Published public private(set) var mossReady = false
    @Published public private(set) var mossOnANE = false
    /// Listening goes on while another app is in front.
    public var runsInBackground: Bool { pipeline == .classic || mossOnANE }

    private var engine: DiarizerEngine?, asr: Transcriber?, moss: MossTranscriber?
    private var mossInbox: [Float] = [], mossEnded = false, mossLoading = false
    private var work: Task<Void, Never>?, asrWork: Task<Void, Never>?
    private var ticker: AnyCancellable?
    private var player: AVAudioPlayer?
    private var mic: AVAudioEngine?
    private var micObservers: [NSObjectProtocol] = []
    /// Ends the audio but lets the models finish what they have heard, see `finish`.
    private var endInput: (() -> Void)?
    private var countedFrames = 0, lights = SeatLights()
    private var cutter = UtteranceCutter()
    private var queue: [Utterance] = []
    /// 16 kHz audio heard so far; the first sample is number `offset` of the stream.
    private var heardAudio: [Float] = [], offset = 0
    private var partialEnd = 0.0
    private var runID = 0
    /// Testing: play files without sound.
    public var muted = false
    /// Test log: (seconds of audio heard, event).
    public private(set) var log: [String] = []

    public init() {}

    public var latency: Double { pipeline == .moss ? 0 : engine?.latencySeconds ?? 0 }
    private var seatLatency: Double { pipeline == .moss ? 0 : engine?.previewLatencySeconds ?? 0 }
    public var canStart: Bool { pipeline == .moss ? mossReady : ready && asrReady }
    public var statusLine: String { pipeline == .moss ? mossStatus : status + "　" + asrStatus }
    public var frontier: Double { Double(activity.count / speakerSlots) / 100 }
    /// End of the previews.
    private var shown: Double { Double((activity.count + preview.count) / speakerSlots) / 100 }
    public var lit: Double { running ? max(0, min(shown, playhead - seatLatency - 0.15)) : frontier }
    /// Confirmed or tentative probability; frames up to `lit` exist.
    public func activity(_ frame: Int, _ slot: Int) -> Float {
        let i = frame * speakerSlots + slot
        return i < activity.count ? activity[i] : preview[i - activity.count]
    }
    public var heard: [Int] { (0..<speakerSlots).filter { talkTime[$0] >= 0.2 } }
    public func language(_ slot: Int) -> String? {
        utterances.last { $0.speaker == slot && !($0.transcript?.language ?? "").isEmpty }.map { languageLabel($0.transcript!.language) }
    }
    public func level(_ slot: Int) -> Float {
        guard running else { return 0 }
        let end = Int(lit * 100), start = max(0, end - 8)
        guard end > start else { return 0 }
        return (start..<end).reduce(Float(0)) { $0 + activity($1, slot) } / Float(end - start)
    }

    // MARK: models

    public func load(directory: URL) async {
        guard engine == nil else { return }
        do {
            let t = Date()
            engine = try await DiarizerEngine(directory: directory)
            ready = true; status = String(format: "Speaker model ready (loaded in %.1f s)", Date().timeIntervalSince(t))
        } catch { status = "Failed to load model: \(error.localizedDescription)" }
    }

    /// The loaded speech recognizer, shared with the transcribe + tidy page.
    public var recognizer: Transcriber? { asr }

    public func loadRecognizer(directory: URL, gpu: Bool = false) async {
        guard asr == nil else { return }
        do {
            let t = Date(), a = try await Transcriber(directory: directory, gpu: gpu)
            _ = try await a.transcribe([Float](repeating: 0, count: 16000))   // first call is slow
            asr = a; asrReady = true
            asrStatus = String(format: "Speech recognition ready (loaded in %.0f s)", Date().timeIntervalSince(t))
        } catch { asrStatus = "Failed to load speech recognition: \(error)" }
    }

    /// Switches between the two pipelines while nothing is running. MOSS (about 1.5 GB) is loaded the first time it is chosen.
    public func use(_ p: Pipeline, mossDirectory: URL?) async {
        guard !running, p != pipeline else { return }
        pipeline = p
        clear()
        guard p == .moss, moss == nil, !mossLoading else { return }
        guard let dir = mossDirectory else { mossStatus = "MOSS model not found"; return }
        mossLoading = true; mossStatus = "MOSS: loading… (the very first time takes about a minute)"
        defer { mossLoading = false }
        do {
            let t = Date()
            // Testing: --window <seconds> of audio MOSS hears again with every update.
            let args = CommandLine.arguments, window = args.firstIndex(of: "--window").flatMap { $0 + 1 < args.count ? Double(args[$0 + 1]) : nil }
            let ane = FileManager.default.fileExists(atPath: dir.appendingPathComponent("cai_i8_shared").path)
            let m = try await Task.detached { try await MossTranscriber(directory: dir, ane: ane, maxWindow: window) }.value
            _ = try await m.update([Float](repeating: 0, count: 32000))
            moss = m; mossReady = true; mossOnANE = ane
            mossStatus = String(format: "MOSS ready on the \(ane ? "Neural Engine" : "GPU") (loaded in %.0f s)", Date().timeIntervalSince(t))
        } catch { mossStatus = "Failed to load MOSS: \(error)" }
    }

    // MARK: live input

    private func clear() {
        source = .none; activity = []; preview = []; playhead = 0; countedFrames = 0; partialEnd = 0; log = []
        talkTime = [Double](repeating: 0, count: speakerSlots)
        utterances = []; queue = []; heardAudio = []; offset = 0; cutter = UtteranceCutter(); pending = nil
        mossInbox = []; mossEnded = false
    }

    private func begin(_ s: Source) -> Int {
        stop()
        clear(); source = s
        running = true
        return runID
    }

    /// The Stop button. MOSS still writes the last words it heard, then checks the last window; pressed again meanwhile it stops at once.
    public func finish() {
        guard pipeline == .moss, running, let end = endInput else { stop(); return }
        endInput = nil; ticker = nil
        mossStatus = "Writing the last words…"
        end()
    }

    public func stop() {
        if running, pipeline == .moss { mossStatus = "Stopped" }
        runID += 1
        work?.cancel(); work = nil
        asrWork = nil
        ticker = nil; endInput = nil
        player?.stop(); player = nil
        closeMic()
        pending = nil
        running = false
    }

    private func closeMic() {
        if let mic { mic.inputNode.removeTap(onBus: 0); mic.stop() }
        mic = nil
        micObservers.forEach(NotificationCenter.default.removeObserver); micObservers = []
    }

    /// iOS gives apps in the background no GPU (MLX would abort), so MOSS on the GPU stops there. The Neural Engine goes on.
    public func inBackground(_ yes: Bool) {
        guard !runsInBackground else { return }
        moss?.paused.withLock { $0 = yes }
        if yes, running { stop(); say("Stopped: MOSS needs the app to stay open") }
    }

    private func fail(_ e: Error) { print("FAIL \(e)"); fflush(stdout); stop(); say("Error: \(e.localizedDescription)") }
    private func say(_ s: String) { if pipeline == .moss { mossStatus = s } else { status = s } }

    /// Runs the diarizer over audio pieces in the order they were heard. The last piece is marked final.
    private func consume(_ stream: AsyncStream<(samples: [Float], final: Bool)>, run: Int) {
        if pipeline == .moss { consumeMoss(stream, run: run); return }
        guard let engine else { return }
        work = Task {
            do {
                await engine.reset()
                for await piece in stream {
                    if runID != run { return }
                    heardAudio += piece.samples
                    if heardAudio.count > 120 * 16000 { heardAudio.removeFirst(60 * 16000); offset += 60 * 16000 }
                    pump()
                    let new = try await engine.feed(piece.samples, final: piece.final)
                    if runID != run { return }
                    if let p = new.preview { preview = p } else if !new.activity.isEmpty { preview.removeFirst(min(preview.count, new.activity.count)) }
                    if !new.activity.isEmpty || piece.final { track(new.activity, final: piece.final) }
                    if piece.final {
                        running = false; count(); pending = nil
                        status = "Playback finished"
                        pump()
                    }
                }
            } catch { if runID == run { fail(error) } }
        }
    }

    /// `muted` is for tests started from the command line; the buttons always play aloud.
    public func play(_ url: URL, muted: Bool = false) {
        guard pipeline == .moss ? mossReady : ready else { return }
        let run = begin(.file(url.lastPathComponent))
        Task {
            do {
                let samples = try await Task.detached { try loadSamples(url) }.value
                guard runID == run else { return }
                guard !samples.isEmpty else { throw RoundtableError("The audio is empty") }
                #if os(iOS)
                try AVAudioSession.sharedInstance().setCategory(.playback)
                try AVAudioSession.sharedInstance().setActive(true)
                #endif
                let p = try AVAudioPlayer(contentsOf: url)
                let (stream, push) = AsyncStream<(samples: [Float], final: Bool)>.makeStream()
                consume(stream, run: run)
                if muted { p.volume = 0 }
                #if os(iOS)
                let route = AVAudioSession.sharedInstance()
                print("PLAY muted=\(muted) volume=\(route.outputVolume) to \(route.currentRoute.outputs.map(\.portName))"); fflush(stdout)
                #endif
                guard p.play() else { throw RoundtableError("Cannot play the audio") }
                player = p
                say(pipeline == .moss ? "MOSS is listening while it plays; text and seats follow by 1 to 3 s"
                    : String(format: "Recognizing while playing; seat lights lag by about %.1f s", seatLatency + 0.15))
                var fed = 0
                endInput = { [weak self] in
                    guard let self, let p = self.player else { return }
                    let upTo = min(samples.count, max(fed, Int(p.currentTime * 16000)))
                    p.stop(); self.player = nil
                    push.yield((Array(samples[fed..<upTo]), true)); push.finish()
                }
                tick { [weak self] in
                    guard let self, let p = self.player else { return }
                    // Only what has already been played goes to the models.
                    let done = !p.isPlaying
                    let upTo = done ? samples.count : min(samples.count, Int(p.currentTime * 16000))
                    self.playhead = Double(upTo) / 16000
                    if upTo - fed >= 1600 || done {
                        push.yield((Array(samples[fed..<max(fed, upTo)]), done)); fed = max(fed, upTo)
                        if done { push.finish(); self.player = nil; self.ticker = nil; self.endInput = nil }
                    }
                }
            } catch { if runID == run { fail(error) } }
        }
    }

    /// The microphone. In meeting mode the session lets other apps play and record at the same time and keeps running
    /// in the background (UIBackgroundModes audio), so a meeting app on speaker can be in front while we listen.
    public func listen(meeting: Bool = false) async {
        print("MIC listen meeting=\(meeting) ready=\(ready)"); fflush(stdout)
        guard pipeline == .moss ? mossReady : ready else { return }
        let granted = await AVCaptureDevice.requestAccess(for: .audio)
        print("MIC permission \(granted)"); fflush(stdout)
        guard granted else { say("No microphone permission"); return }
        let run = begin(meeting ? .meeting : .microphone)
        do {
            #if os(iOS)
            let session = AVAudioSession.sharedInstance()
            if meeting {
                try session.setCategory(.playAndRecord, mode: .default, options: [.mixWithOthers, .defaultToSpeaker])
            } else {
                try session.setCategory(.record, mode: .measurement)
            }
            try session.setActive(true)
            #endif
            let recorder = AVAudioEngine()
            let format = recorder.inputNode.outputFormat(forBus: 0)
            guard format.sampleRate > 0 else { throw RoundtableError("No microphone available") }
            let rs = try Resampler(from: format)
            let (stream, push) = AsyncStream<(samples: [Float], final: Bool)>.makeStream()
            let level = MicLevel(enabled: meeting)
            // Testing: --record <file.wav> keeps what the microphone heard (16 kHz). Off unless asked for.
            let args = CommandLine.arguments
            let keep = try args.firstIndex(of: "--record").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }.map {
                try AVAudioFile(forWriting: URL(fileURLWithPath: $0), settings: modelFormat.settings)
            }
            if keep != nil { print("MIC recording to a file"); fflush(stdout) }
            recorder.inputNode.installTap(onBus: 0, bufferSize: 4800, format: format) { buffer, _ in
                if let s = try? rs.convert(buffer), !s.isEmpty {
                    level.add(s); push.yield((s, false))
                    if let keep, let b = AVAudioPCMBuffer(pcmFormat: modelFormat, frameCapacity: AVAudioFrameCount(s.count)) {
                        b.frameLength = b.frameCapacity
                        s.withUnsafeBufferPointer { b.floatChannelData![0].update(from: $0.baseAddress!, count: s.count) }
                        try? keep.write(from: b)
                    }
                }
            }
            try recorder.start()
            print("MIC recorder started, \(format.sampleRate) Hz"); fflush(stdout)
            mic = recorder
            endInput = { [weak self] in self?.closeMic(); push.yield(([], true)); push.finish() }
            if pipeline == .moss { say("MOSS is listening; text and seats follow by 1 to 3 s") }
            else { status = meeting ? String(format: "Meeting mode: keeps listening in the background. Seat lights lag by about %.1f s", seatLatency + 0.15)
                             : String(format: "Listening; seat lights lag by about %.1f s", seatLatency + 0.15) }
            #if os(iOS)
            if meeting {
                // A call can take the audio session away; take it back and restart the recorder when allowed.
                let restart: @Sendable (Notification) -> Void = { [weak self] n in
                    print("MIC event \(n.name.rawValue) \(n.userInfo ?? [:])"); fflush(stdout)
                    Task { @MainActor in
                        guard let self, self.runID == run, let mic = self.mic, !mic.isRunning else { return }
                        try? AVAudioSession.sharedInstance().setActive(true)
                        do { try mic.start(); print("MIC restarted"); fflush(stdout) } catch { print("MIC restart failed: \(error)"); fflush(stdout) }
                    }
                }
                let nc = NotificationCenter.default
                micObservers = [AVAudioSession.interruptionNotification, AVAudioSession.routeChangeNotification,
                                AVAudioSession.mediaServicesWereResetNotification, .AVAudioEngineConfigurationChange].map {
                    nc.addObserver(forName: $0, object: nil, queue: nil, using: restart)
                }
            }
            #endif
            consume(stream, run: run)
            liveClock()
        } catch { fail(error) }
    }

    /// Smooth clock that stays on the audio actually received.
    private func liveClock() {
        var last = Date()
        tick { [weak self] in
            guard let self else { return }
            let now = Date(), real = Double(self.offset + self.heardAudio.count) / 16000
            self.playhead = min(real + 0.1, max(real - 0.3, self.playhead + now.timeIntervalSince(last))); last = now
        }
    }

    /// Testing: plays a file `rounds` times without and with previews, for comparing power and speed.
    public func benchPreviews(_ url: URL, rounds: Int) async {
        for r in 0..<rounds {
            for on in r % 2 == 0 ? [false, true] : [true, false] {
                await engine?.setPreviews(on)
                let name = "\(on ? "on" : "off")-\(r + 1)", start = Date()
                play(url, muted: true)
                repeat { try? await Task.sleep(for: .milliseconds(200)) } while running
                print("WINDOW", name, start.ISO8601Format(.iso8601(timeZone: .gmt, includingFractionalSeconds: true)), Date().ISO8601Format(.iso8601(timeZone: .gmt, includingFractionalSeconds: true)), "thermal", ProcessInfo.processInfo.thermalState.rawValue)
                for (k, v) in [("chunk", await engine?.chunkMs ?? []), ("preview", await engine?.previewMs ?? [])] where !v.isEmpty {
                    let s = v.sorted(); print(String(format: "TIMING %@ %@ n=%d p50=%.1f p90=%.1f max=%.1f ms", name, k, s.count, s[s.count / 2], s[s.count * 9 / 10], s.last!))
                }
                for l in log { print("LOG \(name)", l) }
                fflush(stdout)
                try? await Task.sleep(for: .seconds(8))
            }
        }
        await engine?.setPreviews(true)
    }

    // MARK: MOSS

    private func consumeMoss(_ stream: AsyncStream<(samples: [Float], final: Bool)>, run: Int) {
        guard let moss else { return }
        work = Task {
            await moss.reset()
            for await piece in stream {
                if runID != run { return }
                offset += piece.samples.count                       // liveClock's count of audio heard
                mossInbox += piece.samples; mossEnded = piece.final
                pumpMoss()
            }
        }
    }

    /// One update at a time, each with all audio that arrived meanwhile (at least a second). At the end the last words are shown first;
    /// then the last window is written once more and checked, which can take several seconds.
    private func pumpMoss() {
        guard asrWork == nil, let moss, mossInbox.count >= 16000 || mossEnded else { return }
        let run = runID, samples = mossInbox, final = mossEnded && mossInbox.isEmpty, upTo = Double(offset) / 16000
        mossInbox = []; if final { mossEnded = false; mossStatus = "Checking the text…" }
        asrWork = Task {
            do {
                let u = try await moss.update(samples, final: final)
                guard runID == run else { return }
                asrWork = nil
                show(u, upTo: upTo, final: final)
                if final { running = false; mossStatus = "Finished"; for s in u.segments { note(String(format: "SEG %.2f %.2f %d ", s.start, s.end, s.person ?? -1) + s.text) } } else { pumpMoss() }
            } catch { if runID == run { fail(error) } }
        }
    }

    /// Every update may correct earlier ones, so the page is rebuilt from the whole list.
    private func show(_ u: MossUpdate, upTo: Double, final: Bool) {
        var lines: [Utterance] = [], unknown: [String] = []
        let frames = Int(upTo * 100)
        var act = [Float](repeating: 0, count: frames * speakerSlots)
        let newest = u.segments.map(\.end).max() ?? 0
        for s in u.segments {
            guard let p = s.person else { unknown.append(s.text); continue }
            // A voice that was still going at the end of the audio keeps its seat lit.
            let end = !final && s.end == newest && upTo - s.end < 0.8 ? upTo : s.end
            for f in max(0, Int(s.start * 100))..<max(0, Int(s.start * 100), min(frames, Int(end * 100))) { act[f * speakerSlots + p] = 1 }
            if let l = lines.last, l.speaker == p, s.start - l.end < 2, s.end - l.start < 20 {
                let old = l.transcript!.text, space = old.last?.isASCII == true || s.text.first?.isASCII == true ? " " : ""
                lines[lines.count - 1].end = max(l.end, s.end)
                lines[lines.count - 1].transcript = Transcript(language: "", text: old + space + s.text, ms: u.ms)
            } else {
                lines.append(Utterance(id: lines.count, speaker: p, start: s.start, end: s.end, transcript: Transcript(language: "", text: s.text, ms: u.ms)))
            }
        }
        for i in lines.indices {
            let t = lines[i].transcript!.text
            lines[i].closed = final || upTo - lines[i].end > 2
            // An unusual language may be Japanese or Korean in Latin letters, which is put right once the turn is over.
            lines[i].transcript = Transcript(language: !lines[i].closed && readsOdd(t) ? "" : writtenLanguage(t), text: t, ms: u.ms)
        }
        activity = act; utterances = lines
        let words = unknown.joined(separator: " ")
        pending = unknown.isEmpty ? nil : Transcript(language: readsOdd(words) ? "" : writtenLanguage(words), text: words, ms: u.ms)
        talkTime = (0..<speakerSlots).map { s in Double((0..<frames).reduce(0) { $0 + (act[$1 * speakerSlots + s] > 0.5 ? 1 : 0) }) / 100 }
        note(String(format: "moss %.0f ms (encoder %.0f, %d calls, %d tokens), audio %.1f s, behind %.1f s, window %.0f s, people %d", u.ms, u.encoderMs, u.calls, u.tokens, upTo, playhead - upTo, u.window, Set(u.segments.compactMap(\.person)).count)
             + (lines.last.map { " | #\($0.speaker + 1) [\($0.transcript!.language)] \($0.transcript!.text.suffix(60))" } ?? ""))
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
        if running {
            lights.update((0..<speakerSlots).filter { level($0) > 0.5 }, at: playhead)
            if lights.on != seats { seats = lights.on; note("seats \(seats.map { $0 + 1 })") }
        }
        if pipeline == .moss { return }        // show() counts
        let end = running ? min(Int((playhead - latency - 0.15) * 100), activity.count / speakerSlots) : activity.count / speakerSlots
        guard end > countedFrames else { return }
        var t = talkTime
        for f in countedFrames..<end { for s in 0..<speakerSlots where activity[f * speakerSlots + s] > 0.5 { t[s] += 0.01 } }
        talkTime = t; countedFrames = end
    }
}
