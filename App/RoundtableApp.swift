import CoreML
import RoundtableKit
import SwiftUI

@main
struct RoundtableApp: App {
    @StateObject private var session = RoundtableSession()
    private let demo = Bundle.main.url(forResource: "roundtable", withExtension: "wav", subdirectory: "Demo")

    var body: some Scene {
        WindowGroup {
            RoundtableView(session: session, demo: demo)
                .task {
                    #if os(iOS)
                    let preset = "fast32-split-w8a8", folder = "ios", units = MLComputeUnits.cpuAndNeuralEngine
                    #else
                    let preset = "fast32", folder = "mac", units = MLComputeUnits.all
                    #endif
                    let mem = CommandLine.arguments.contains("--mem")
                    if mem { print("MEM start:", memoryLine()) }
                    await session.load(preset: preset, directory: Bundle.main.resourceURL!.appendingPathComponent(folder), units: units)
                    if mem { print("MEM diarizer loaded:", memoryLine()) }
                    await session.loadRecognizer(directory: Bundle.main.resourceURL!.appendingPathComponent("asr"))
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
