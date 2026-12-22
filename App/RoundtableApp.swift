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

    var body: some Scene {
        WindowGroup {
            TabView(selection: $tab) {
                RoundtableView(session: session, demo: demo)
                    .tabItem { Label("Roundtable", systemImage: "person.3.fill") }.tag(0)
                TidyView(model: tidy, session: session)
                    .tabItem { Label("Transcribe", systemImage: "text.badge.checkmark") }.tag(1)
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
                        NotificationCenter.default.addObserver(forName: n, object: nil, queue: .main) { _ in print("APP", label); fflush(stdout) }
                    }
                    #endif
                    // Testing: --play <path> opens a recording, --autoplay the bundled one, --log prints every result as it came.
                    let args = CommandLine.arguments
                    if let i = args.firstIndex(of: "--play"), i + 1 < args.count { session.play(URL(fileURLWithPath: args[i + 1])) }
                    if args.contains("--autoplay"), let demo { session.play(demo) }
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
