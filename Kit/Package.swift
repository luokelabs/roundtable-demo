// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "RoundtableKit",
    platforms: [.macOS("27.0"), .iOS("27.0")],  // Core AI
    products: [
        .library(name: "RoundtableKit", targets: ["RoundtableKit"]),
        .executable(name: "rtbench", targets: ["rtbench"]),
        .executable(name: "tidybench", targets: ["tidybench"]),
        .executable(name: "mossbench", targets: ["mossbench"]),
    ],
    dependencies: [
        // Only the diarizer is needed: the traits leave out TTS and the NeMo text engine.
        .package(url: "https://github.com/FluidInference/FluidAudio",
                 revision: "21da845be254c736aa7f02e68e0b5e129f8deb6f", traits: ["Diarizer"]),
        // Transcript cleaning (Qwen3.5-0.8B on the GPU); same version as ios-asr-tidy.
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.32.3"),
    ],
    targets: [
        .target(name: "RoundtableKit", dependencies: ["FluidAudio", .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift")], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "tidybench", dependencies: ["RoundtableKit"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "mossbench", dependencies: ["RoundtableKit"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "rtbench", dependencies: ["RoundtableKit"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
