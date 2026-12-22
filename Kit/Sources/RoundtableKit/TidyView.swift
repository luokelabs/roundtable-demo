// "Transcribe + tidy" page: record (or pick a bundled sample), Qwen3-ASR-1.7B transcribes it on the ANE, then
// Qwen3.5-0.8B cleans the text (fillers, false starts and repeats out, numbers as digits). Shows both texts and the time
// of each step.
import AVFoundation
import SwiftUI
#if os(iOS)
import UIKit
#endif

public struct TidySample: Identifiable, Sendable {
    public let id: Int, title: String, url: URL, expected: String
}

/// Bundled samples: Demo/tidy/1.wav ... 4.wav.
public func tidySamples() -> [TidySample] {
    let info: [(String, String)] = [
        ("Self-correction", "Can we move the meeting to Wednesday afternoon?"),
        ("Fillers", "I was wondering if you could help me move on Saturday."),
        ("Repeats", "I just sent you the file. Can you take a look before lunch?"),
        ("Numbers", "The total is $25 and it's due on March 3."),
    ]
    return info.enumerated().compactMap { i, x in
        Bundle.main.url(forResource: "\(i + 1)", withExtension: "wav", subdirectory: "Demo/tidy").map {
            TidySample(id: i + 1, title: "\(i + 1) " + x.0, url: $0, expected: x.1)
        }
    }
}

@MainActor
public final class TidyModel: ObservableObject {
    @Published public var status = "Loading the cleanup model…"
    @Published public var busy = false
    @Published public var recording = false
    @Published public var raw = ""
    @Published public var clean = ""
    @Published public var expected: String?
    @Published public var asrMs: Double?
    @Published public var tidyMs: Double?
    @Published public var detail = ""
    @Published public var recSeconds = 0.0
    @Published public private(set) var ready = false

    private var tidier: Tidier?
    private let session: RoundtableSession
    private var mic: AVAudioEngine?
    private var heard: [Float] = []

    public init(session: RoundtableSession) { self.session = session }

    public func load(directory: URL) async {
        guard tidier == nil else { return }
        do {
            let t0 = Date()
            // ANE by default; --tidy-gpu keeps the MLX (GPU) version for comparison.
            let ane = !CommandLine.arguments.contains("--tidy-gpu")
            let t = try await Task.detached { try await Tidier(directory: directory, ane: ane) }.value
            try await t.warm()
            _ = try await t.tidy("Um, so the the test is, like, done.")   // compile the draft shapes too
            tidier = t; ready = true
            status = String(format: "Cleanup model ready (Qwen3.5-0.8B on %@, loaded in %.1f s)", ane ? "ANE" : "GPU", Date().timeIntervalSince(t0))
        } catch { status = "Cleanup model failed to load: \(error)" }
    }

    private var runID = 0, shown = 0
    private var player: AVAudioPlayer?

    /// Live pipeline: while the audio plays (or is recorded), the part heard so far is transcribed again every ~0.3 s
    /// (the previous answer is the draft, so this is cheap) and the transcript is tidied, the clean text growing call by
    /// call. When the audio ends, one last pass over all of it gives the final texts and the times shown.
    struct LiveStats { var passes = 0, asrMs: [Double] = [], tidyMs: [Double] = [], lag = 0.0, finalAsr = 0.0, finalTidy = 0.0, ok = false }

    @discardableResult
    private func live(name: String, expected: String?, audio: @escaping () -> [Float], finished: @escaping () -> Bool) async -> LiveStats? {
        var st = LiveStats()
        guard let tidier, let asr = session.recognizer else { status = "Speech recognition is still loading"; return nil }
        runID += 1
        let run = runID
        busy = true; defer { busy = false }
        raw = ""; clean = ""; asrMs = nil; tidyMs = nil; detail = ""; self.expected = expected
        var draft: [Int] = [], done = 0, endAt: Double?, passes = 0
        while runID == run {
            let ended = finished(), x = audio()
            if ended, endAt == nil { endAt = nowMs() }
            if x.count < 8000 {                        // under 0.5 s: nothing to show yet
                if ended { status = "Audio is too short"; return nil }
                try? await Task.sleep(nanoseconds: 100_000_000); continue
            }
            if !ended && x.count - done < 4800 { try? await Task.sleep(nanoseconds: 50_000_000); continue }
            do {
                let t = try await asr.transcribe(x, draft: draft)
                draft = t.tokens; done = x.count; passes += 1; st.asrMs.append(t.ms)
                guard runID == run else { return nil }
                raw = t.text
                guard !t.text.isEmpty else { if ended { status = "No speech heard"; return nil }; continue }
                shown = 0
                guard let r = try? await tidier.tidy(t.text, onStep: { [weak self] n, text in
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            // Only grow the shown text: a pass restarts from its first token, and a change in the
                            // middle (Tuesday -> Wednesday) waits for the pass to finish, so the box never flickers.
                            guard let self, self.runID == run, n > self.shown, text.count > self.clean.count, text.hasPrefix(self.clean) else { return }
                            self.shown = n; self.clean = text
                        }
                    }
                }) else { status = "Cleanup failed"; return nil }
                guard runID == run else { return nil }
                shown = Int.max; clean = r.text; st.tidyMs.append(r.ms)
                if CommandLine.arguments.contains("--tidy-all") { print("PASS", name, passes, x.count, "| tokens=\(r.tokens) raw=\(t.text) | clean=\(r.text) |", memoryLine()); fflush(stdout) }
                if !ended {
                    status = String(format: "Listening, transcribing, cleaning up… (%.1f s heard)", Double(x.count) / 16000)
                    continue
                }
                asrMs = t.ms; tidyMs = r.ms
                let lag = endAt.map { nowMs() - $0 } ?? 0
                detail = String(format: "Audio %.1f s, %d live updates, final result %.0f ms after the end · Last cleanup: %d prompt tokens (%d cached), prefill %.0f ms, %d output tokens in %d calls",
                                Double(x.count) / 16000, passes, lag, r.promptTokens, r.cachedTokens, r.prefillMs, r.tokens, r.calls)
                let ok = expected.map { $0 == r.text }
                status = ok == nil ? "Done" : (ok! ? "Done: matches the expected text ✓" : "Done: differs from the expected text ✗")
                print(String(format: "TIDY %@ passes=%d lag=%.0fms asr=%.0fms tidy=%.0fms prefill=%.0fms tokens=%d calls=%d ok=%@ | raw=%@ | clean=%@",
                             name, passes, lag, t.ms, r.ms, r.prefillMs, r.tokens, r.calls, ok.map { $0 ? "yes" : "NO" } ?? "-", t.text, r.text))
                fflush(stdout)
                st.passes = passes; st.lag = lag; st.finalAsr = t.ms; st.finalTidy = r.ms; st.ok = ok ?? false
                return st
            } catch { status = "Error: \(error)"; return nil }
        }
        return nil
    }

    /// Power / speed test: the samples are fed at real-time speed without playing them (no speaker power), `rounds`
    /// times, after a 20 s idle baseline. Whole-device power from the battery gauge (unplugged phone only).
    public func bench(rounds: Int, label: String) async {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true   // a locked screen would stop the test
        #endif
        let bat = Battery.shared
        bat.start()
        let iso = ISO8601DateFormatter(); iso.timeZone = .current
        print("BENCH \(label) START", iso.string(from: Date()), "(idle 20 s first)"); fflush(stdout)
        print("BENCH \(label) battery", bat.info()); fflush(stdout)
        status = "Power test: idling 20 s for a baseline…"
        let b0 = nowMs()
        try? await Task.sleep(nanoseconds: 20_000_000_000)
        let idle = bat.stats(b0, nowMs())
        print("BENCH \(label) idle", idle); fflush(stdout)
        var all = LiveStats(), audioS = 0.0, okN = 0, n = 0
        let w0 = nowMs(), r0 = TaskRes.now()
        print("BENCH \(label) RUN", iso.string(from: Date())); fflush(stdout)
        for r in 0..<rounds {
            for s in tidySamples() {
                guard let x = try? loadSamples(s.url) else { continue }
                let dur = Double(x.count) / 16000 * 1000, t0 = nowMs()
                guard let st = await live(name: "\(label)-r\(r)-s\(s.id)", expected: s.expected,
                                          audio: { Array(x.prefix(Int(min(dur, nowMs() - t0) * 16))) },
                                          finished: { nowMs() - t0 >= dur }) else { continue }
                print("BENCH \(label) sample", s.id, "round", r, bat.stats(t0, nowMs()), "ok", st.ok); fflush(stdout)
                all.passes += st.passes; all.asrMs += st.asrMs; all.tidyMs += st.tidyMs; all.lag += st.lag
                all.finalAsr += st.finalAsr; all.finalTidy += st.finalTidy
                audioS += dur / 1000; okN += st.ok ? 1 : 0; n += 1
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
        let w1 = nowMs(), pw = bat.stats(w0, w1)
        func mean(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.reduce(0, +) / Double(a.count) }
        func p90(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[Int(Double(a.count - 1) * 0.9)] }
        let busyS = (all.asrMs.reduce(0, +) + all.tidyMs.reduce(0, +)) / 1000
        let line = String(format: "BENCH %@ SUMMARY runs=%d ok=%d audio=%.1fs wall=%.1fs passes=%d asr_pass_ms mean=%.0f p90=%.0f tidy_pass_ms mean=%.0f p90=%.0f final_asr=%.0f final_tidy=%.0f lag=%.0f busy=%.0f%% | power %@ idle %@ | %@",
                          label, n, okN, audioS, (w1 - w0) / 1000, all.passes, mean(all.asrMs), p90(all.asrMs), mean(all.tidyMs), p90(all.tidyMs),
                          all.finalAsr / Double(max(n, 1)), all.finalTidy / Double(max(n, 1)), all.lag / Double(max(n, 1)),
                          busyS / ((w1 - w0) / 1000) * 100, "\(pw)", "\(idle)", TaskRes.now().since(r0) + " · " + memoryLine())
        print(line); print("BENCH \(label) END", iso.string(from: Date())); fflush(stdout)
        // second idle window for the baseline (the one right after loading reads high)
        try? await Task.sleep(nanoseconds: 30_000_000_000)
        print("BENCH \(label) IDLE2-END", iso.string(from: Date()), "(idle since END)"); fflush(stdout)
        status = "Power test done"
    }

    /// Plays a bundled sample and shows the transcript and the clean text as it plays.
    public func runSample(_ s: TidySample) async {
        guard let x = try? loadSamples(s.url) else { status = "Can’t read \(s.url.lastPathComponent)"; return }
        do {
            #if os(iOS)
            try AVAudioSession.sharedInstance().setCategory(.playback)
            try AVAudioSession.sharedInstance().setActive(true)
            #endif
            let p = try AVAudioPlayer(contentsOf: s.url)
            player?.stop(); player = p
            p.play()
            status = "Playing…"
            await live(name: "sample\(s.id)", expected: s.expected,
                       audio: { p.isPlaying ? Array(x.prefix(Int(p.currentTime * 16000))) : x },
                       finished: { !p.isPlaying })
        } catch { status = "Playback failed: \(error)" }
    }

    public func toggleRecording() async {
        if recording { stopRecording(); return }
        guard await AVCaptureDevice.requestAccess(for: .audio) else { status = "No microphone access"; return }
        do {
            #if os(iOS)
            try AVAudioSession.sharedInstance().setCategory(.record, mode: .measurement)
            try AVAudioSession.sharedInstance().setActive(true)
            #endif
            let engine = AVAudioEngine()
            let format = engine.inputNode.outputFormat(forBus: 0)
            guard format.sampleRate > 0 else { throw RoundtableError("No microphone available") }
            let rs = try Resampler(from: format)
            heard = []; recSeconds = 0
            engine.inputNode.installTap(onBus: 0, bufferSize: 4800, format: format) { [weak self] buffer, _ in
                guard let s = try? rs.convert(buffer), !s.isEmpty else { return }
                Task { @MainActor in
                    guard let self, self.recording else { return }
                    self.heard += s; self.recSeconds = Double(self.heard.count) / 16000
                    if self.recSeconds >= Transcriber.maxSeconds { self.stopRecording() }
                }
            }
            try engine.start()
            mic = engine; recording = true
            status = String(format: "Recording… tap again to stop (up to %.0f s)", Transcriber.maxSeconds)
            await live(name: "mic", expected: nil, audio: { [unowned self] in heard }, finished: { [unowned self] in !recording })
        } catch { status = "Recording failed: \(error)" }
    }

    private func stopRecording() {
        guard let engine = mic else { return }
        engine.inputNode.removeTap(onBus: 0); engine.stop(); mic = nil; recording = false
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }
}

public struct TidyView: View {
    @ObservedObject var model: TidyModel
    @ObservedObject var session: RoundtableSession
    private let samples = tidySamples()

    public init(model: TidyModel, session: RoundtableSession) { self.model = model; self.session = session }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Transcribe + clean up").font(.title2.bold())
                Text("Qwen3-ASR-1.7B transcribes, then Qwen3.5-0.8B removes fillers, self-corrections and repeats, and writes numbers as digits. Everything runs on device.")
                    .font(.footnote).foregroundStyle(.secondary)

                LazyVGrid(columns: [GridItem(.adaptive(minimum: 160))], spacing: 8) {
                    ForEach(samples) { s in
                        Button { Task { await model.runSample(s) } } label: { Label(s.title, systemImage: "play.fill").lineLimit(1).frame(maxWidth: .infinity, alignment: .leading) }
                            .buttonStyle(.bordered).disabled(!canRun || model.recording)
                    }
                }
                Button { Task { await model.toggleRecording() } } label: {
                    Label(model.recording ? String(format: "Stop (%.1f s)", model.recSeconds) : "Record",
                          systemImage: model.recording ? "stop.circle.fill" : "mic.fill").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent).tint(model.recording ? .red : .accentColor)
                .disabled(!model.recording && !canRun)

                HStack(spacing: 8) {
                    if model.busy { ProgressView().controlSize(.small) }
                    Text(session.asrReady ? model.status : session.asrStatus).font(.caption).foregroundStyle(.secondary)
                }.frame(minHeight: 22)

                box("Transcript", model.raw, ms: model.asrMs, color: .secondary)
                box("Cleaned up", model.clean, ms: model.tidyMs, color: .primary)
                if let e = model.expected {
                    Text("Expected: " + e).font(.caption).foregroundStyle(model.clean == e ? .green : .orange)
                }
                if !model.detail.isEmpty { Text(model.detail).font(.caption2).foregroundStyle(.secondary) }
            }
            .padding(16)
        }
        .background(Color.black.ignoresSafeArea())
        .environment(\.colorScheme, .dark)
    }

    private var canRun: Bool { model.ready && session.asrReady && !model.busy }

    private func box(_ title: String, _ text: String, ms: Double?, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).font(.subheadline.bold())
                Spacer()
                if let ms { Text(String(format: "%.0f ms", ms)).font(.subheadline.monospacedDigit()).foregroundStyle(.blue) }
            }
            Text(text.isEmpty ? "—" : text).font(.body).foregroundStyle(color).textSelection(.enabled)
                .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.gray.opacity(0.22)))
    }
}
