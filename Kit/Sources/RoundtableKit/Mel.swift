// Whisper-style log-mel (n_fft 400, hop 160; 128 bins for Qwen3-ASR, 80 for MOSS), matching the WhisperFeatureExtractor Qwen3-ASR was trained with.
import Accelerate
import Foundation

struct LogMel {
    static let nfft = 400, hop = 160, freqs = 201
    let bins: Int
    private let cosT: [Float], sinT: [Float], filters: [Float]   // [freqs x nfft] windowed, [bins x freqs]

    init(bins: Int = 128) {
        self.bins = bins
        let n = Self.nfft, f = Self.freqs
        var c = [Float](repeating: 0, count: f * n), s = c
        for k in 0..<f { for t in 0..<n {
            let w = 0.5 - 0.5 * cos(2 * Double.pi * Double(t) / Double(n)), a = 2 * Double.pi * Double(k * t % n) / Double(n)
            c[k * n + t] = Float(w * cos(a)); s[k * n + t] = Float(w * sin(a))
        } }
        cosT = c; sinT = s
        // Slaney mel scale and area normalisation, 0-8000 Hz.
        let logStep = log(6.4) / 27
        func toMel(_ hz: Double) -> Double { hz < 1000 ? hz * 3 / 200 : 15 + log(hz / 1000) / logStep }
        func toHz(_ m: Double) -> Double { m < 15 ? m * 200 / 3 : 1000 * exp(logStep * (m - 15)) }
        let top = toMel(8000)
        let pts = (0..<(bins + 2)).map { toHz(top * Double($0) / Double(bins + 1)) }
        var fb = [Float](repeating: 0, count: bins * f)
        for m in 0..<bins { for k in 0..<f {
            let hz = Double(k) * 8000 / Double(f - 1)
            let v = min((hz - pts[m]) / (pts[m + 1] - pts[m]), (pts[m + 2] - hz) / (pts[m + 2] - pts[m + 1]))
            fb[m * f + k] = Float(max(0, v) * 2 / (pts[m + 2] - pts[m]))
        } }
        filters = fb
    }

    /// Returns [bins x frames], row-major, frames = samples / 160.
    func callAsFunction(_ x: [Float]) -> (mel: [Float], frames: Int) {
        let n = Self.nfft, f = Self.freqs, frames = x.count / Self.hop, pad = n / 2
        guard frames > 0, x.count > pad else { return ([], 0) }
        let padded = (1...pad).reversed().map { x[$0] } + x + (1...pad).map { x[x.count - 1 - $0] }
        var cols = [Float](repeating: 0, count: n * frames)          // [nfft x frames]
        for t in 0..<frames { for i in 0..<n { cols[i * frames + t] = padded[t * Self.hop + i] } }
        var re = [Float](repeating: 0, count: f * frames), im = re
        vDSP_mmul(cosT, 1, cols, 1, &re, 1, vDSP_Length(f), vDSP_Length(frames), vDSP_Length(n))
        vDSP_mmul(sinT, 1, cols, 1, &im, 1, vDSP_Length(f), vDSP_Length(frames), vDSP_Length(n))
        for i in 0..<re.count { re[i] = re[i] * re[i] + im[i] * im[i] }
        var mel = [Float](repeating: 0, count: bins * frames)
        vDSP_mmul(filters, 1, re, 1, &mel, 1, vDSP_Length(bins), vDSP_Length(frames), vDSP_Length(f))
        var top = -Float.infinity
        for i in 0..<mel.count { mel[i] = log10(max(mel[i], 1e-10)); top = max(top, mel[i]) }
        for i in 0..<mel.count { mel[i] = (max(mel[i], top - 8) + 4) / 4 }
        return (mel, frames)
    }
}
