import CoreML
import RoundtableKit
import SwiftUI
#if os(iOS)
import UIKit
#endif

@main
struct RoundtableApp: App {
    @StateObject private var session = RoundtableSession()
    @StateObject private var tidy: TidyModel
    @State private var tab = CommandLine.arguments.contains("--tidy-all") ? 1 : 0

    init() {
        let s = RoundtableSession()
        _session = StateObject(wrappedValue: s)
        _tidy = StateObject(wrappedValue: TidyModel(session: s))
    }
    private let demo = Bundle.main.url(forResource: "roundtable", withExtension: "wav", subdirectory: "Demo")

    /// The MOSS pipeline (bundled when present: Models/moss in the Mac app, Models/moss-ane in Roundtable-MOSS-iOS).
    /// Testing: --model <folder in Documents> takes that one instead, so that one app can run both versions.
    private var mossDirectory: URL? {
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--model"), i + 1 < args.count { return URL.documentsDirectory.appendingPathComponent(args[i + 1]) }
        return ["moss-ane", "moss"].map { Bundle.main.resourceURL!.appendingPathComponent($0) }.first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("vocab.json").path) }
    }
    /// Built with MOSS and without the other models: no switch and no Transcribe page.
    private var mossOnly: Bool { mossDirectory != nil && !FileManager.default.fileExists(atPath: Bundle.main.resourceURL!.appendingPathComponent("asr").path) }

    var body: some Scene {
        WindowGroup {
            TabView(selection: $tab) {
                RoundtableView(session: session, demo: demo, mossDirectory: mossOnly ? nil : mossDirectory)
                    .tabItem { Label("Roundtable", systemImage: "person.3.fill") }.tag(0)
                if !mossOnly {
                    TidyView(model: tidy, session: session)
                        .tabItem { Label("Transcribe", systemImage: "text.badge.checkmark") }.tag(1)
                }
            }
                .preferredColorScheme(.dark)   // both pages are dark: status bar and tab bar match
                .task {
                    #if os(iOS)
                    let preset = "fast32-split-w8a8", folder = "ios", units = MLComputeUnits.cpuAndNeuralEngine
                    #else
                    let preset = "fast32", folder = "mac", units = MLComputeUnits.all
                    #endif
                    let args0 = CommandLine.arguments
                    let mem = args0.contains("--mem")
                    if mem { print("MEM start:", memoryLine()) }
                    // --moss starts with the MOSS pipeline; with --only it leaves the other models out.
                    if args0.contains("--moss") || mossOnly { await session.use(.moss, mossDirectory: mossDirectory); print("MOSS", session.mossStatus); fflush(stdout) }
                    let only = mossOnly || args0.contains("--moss") && args0.contains("--only")
                    if only, mem {
                        #if os(iOS)
                        UIApplication.shared.isIdleTimerDisabled = true
                        #endif
                        Task {
                            var played = false
                            while true {
                                // Testing: --exit ends the app after the recording, so that a script can go on.
                                if played, !session.running, args0.contains("--exit") { try? await Task.sleep(for: .seconds(3)); print("EXIT"); fflush(stdout); exit(0) }
                                played = played || session.running
                                print(String(format: "MEM wall %.1f at %.0f s%@:", Date().timeIntervalSince1970, session.playhead, session.running ? "" : " (stopped)"), memoryLine(), "thermal", ProcessInfo.processInfo.thermalState.rawValue); fflush(stdout)
                                try? await Task.sleep(nanoseconds: 2_000_000_000)
                            }
                        }
                    }
                    if !only {
                    await session.load(preset: preset, directory: Bundle.main.resourceURL!.appendingPathComponent(folder), units: units)
                    if mem { print("MEM diarizer loaded:", memoryLine()) }
                    // Testing: --asr-gpu runs speech recognition (encoder + decoder) on the GPU instead of the ANE.
                    await session.loadRecognizer(directory: Bundle.main.resourceURL!.appendingPathComponent("asr"), gpu: args0.contains("--asr-gpu"))
                    if mem {
                        print("MEM recognizer loaded:", memoryLine())
                        Task {
                            while true {
                                try? await Task.sleep(nanoseconds: 5_000_000_000)
                                print(String(format: "MEM at %.0f s%@:", session.playhead, session.running ? "" : " (stopped)"), memoryLine()); fflush(stdout)
                            }
                        }
                    }
                    print("READY", session.status, session.asrStatus)
                    await tidy.load(directory: Bundle.main.resourceURL!.appendingPathComponent("tidy"))
                    print("TIDY READY", tidy.status); fflush(stdout)
                    }
                    // Testing: --tidy-all runs the four bundled samples twice (the second round is warm).
                    if CommandLine.arguments.contains("--tidy-all") {
                        for _ in 0..<2 {
                            for s in tidySamples() {
                                await tidy.runSample(s)
                                try? await Task.sleep(for: .seconds(4))   // time to read the result before the next one
                            }
                        }
                        print("TIDY ALL DONE"); fflush(stdout)
                    }
                    // Testing: --tidy-bench <rounds> feeds the samples at real-time speed (silently) and measures power.
                    if let i = args0.firstIndex(of: "--tidy-bench") {
                        let rounds = i + 1 < args0.count ? Int(args0[i + 1]) ?? 3 : 3
                        await tidy.bench(rounds: rounds, label: args0.contains("--asr-gpu") ? "asr-gpu" : "asr-ane")
                        exit(0)   // lets the test script go on to the next run
                    }
                    #if os(iOS)
                    // Testing: does the app keep running when another app is in front?
                    for (n, label) in [(UIApplication.didEnterBackgroundNotification, "background"), (UIApplication.willEnterForegroundNotification, "foreground")] {
                        NotificationCenter.default.addObserver(forName: n, object: nil, queue: .main) { _ in
                            print("APP", label); fflush(stdout)
                            MainActor.assumeIsolated { session.inBackground(label == "background") }
                        }
                    }
                    #endif
                    // Testing: --play <path> opens a recording, --autoplay the bundled one, --log prints every result as it came.
                    let args = CommandLine.arguments
                    if let i = args.firstIndex(of: "--play"), i + 1 < args.count { 
                        // A bare name is a file in the app's Documents folder.
                        session.play(args[i + 1].hasPrefix("/") ? URL(fileURLWithPath: args[i + 1]) : URL.documentsDirectory.appendingPathComponent(args[i + 1]), muted: args.contains("--mute"))
                    }
                    // Testing: --stop-after <s> presses the Stop button that many seconds into the audio.
                    if let i = args.firstIndex(of: "--stop-after"), i + 1 < args.count, let s = Double(args[i + 1]) {
                        Task { while session.playhead < s { try? await Task.sleep(for: .milliseconds(50)) }; print("STOP at \(session.playhead)"); fflush(stdout); session.finish() }
                    }
                    if args.contains("--autoplay"), let demo { session.play(demo, muted: args.contains("--mute")) }
                    if args.contains("--log") {
                        Task {
                            var n = 0
                            while true {
                                try? await Task.sleep(nanoseconds: 300_000_000)
                                for l in session.log.dropFirst(n) { print("LOG", l) }
                                n = session.log.count; fflush(stdout)
                            }
                        }
                    }
                    if args.contains("--placement") {
                        let root = Bundle.main.resourceURL!
                        let models = (try? FileManager.default.contentsOfDirectory(at: root.appendingPathComponent(folder), includingPropertiesForKeys: nil)) ?? []
                        for m in models + [root.appendingPathComponent("asr/e17m.mlmodelc")] where m.pathExtension == "mlmodelc" {
                            print("PLACEMENT", m.lastPathComponent, await placement(m, .cpuAndNeuralEngine))
                        }
                    }
                }
        }
        #if os(macOS)
        .defaultSize(width: 1120, height: 720)
        #endif
    }
}
