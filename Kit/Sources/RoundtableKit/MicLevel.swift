import Foundation

/// Test log for meeting mode: microphone level every 2 s, to see whether sound still arrives with a call app in front.
final class MicLevel: @unchecked Sendable {
    private let enabled: Bool
    private let lock = NSLock()
    private var n = 0, sq = 0.0, peak: Float = 0, last = Date()
    init(enabled: Bool) { self.enabled = enabled }
    func add(_ x: [Float]) {
        guard enabled else { return }
        lock.lock(); defer { lock.unlock() }
        n += x.count; sq += x.reduce(0.0) { $0 + Double($1 * $1) }; peak = max(peak, x.map(abs).max() ?? 0)
        guard Date().timeIntervalSince(last) >= 2 else { return }
        print(String(format: "MIC %.2f s rms %.4f peak %.3f", Double(n) / 16000, (sq / Double(max(1, n))).squareRoot(), peak)); fflush(stdout)
        n = 0; sq = 0; peak = 0; last = Date()
    }
}
