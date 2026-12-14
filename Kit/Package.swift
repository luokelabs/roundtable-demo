// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "RoundtableKit",
    platforms: [.macOS("27.0"), .iOS("27.0")],  // Core AI
    products: [
        .library(name: "RoundtableKit", targets: ["RoundtableKit"]),
        .executable(name: "rtbench", targets: ["rtbench"]),
    ],
    dependencies: [
        // Only the diarizer is needed: the traits leave out TTS and the NeMo text engine.
        .package(url: "https://github.com/FluidInference/FluidAudio",
                 revision: "21da845be254c736aa7f02e68e0b5e129f8deb6f", traits: ["Diarizer"])
    ],
    targets: [
        .target(name: "RoundtableKit", dependencies: ["FluidAudio"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "rtbench", dependencies: ["RoundtableKit"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
