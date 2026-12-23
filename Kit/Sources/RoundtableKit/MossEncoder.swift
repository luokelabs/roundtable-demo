// MOSS's ears: Whisper-medium encoder + adaptor in MLX (8-bit), log-mel in, one 1024-d row per 80 ms out. Two sets of weights in
// one file: distilled ones for 8 and 20 s windows, the original for 30 s. Not Core ML: its compiled GPU programs live in
// ~/Library/Caches, which macOS empties while the app is running when the disk is nearly full, and the next prediction then aborts.
import Foundation
import MLX
import MLXNN

final class MossEncoder {
    private struct Linear { let w: MLXArray, s: MLXArray, q: MLXArray, b: MLXArray?
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let y = quantizedMM(x, w, scales: s, biases: q, transpose: true, groupSize: 64, bits: 8)
            return b.map { y + $0 } ?? y
        }
    }
    private struct Norm { let w: MLXArray, b: MLXArray, eps: Float
        func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: w, bias: b, eps: eps) }
    }
    private struct Layer { let n1, n2: Norm; let q, k, v, o, up, down: Linear }
    private struct Net {
        let conv1, conv1b, conv2, conv2b, places: MLXArray, layers: [Layer], norm: Norm, a0, a2: Linear, a3: Norm, act: (MLXArray) -> MLXArray

        func callAsFunction(_ mel: MLXArray) -> MLXArray {
            var x = act(conv1d(mel, conv1, padding: 1) + conv1b)
            x = act(conv1d(x, conv2, stride: 2, padding: 1) + conv2b)
            let T = x.dim(1), D = x.dim(2)
            x = x + places[0..<T]
            func split(_ y: MLXArray) -> MLXArray { y.reshaped(1, T, 16, D / 16).transposed(0, 2, 1, 3) }
            for l in layers {
                let h = l.n1(x)
                let a = MLXFast.scaledDotProductAttention(queries: split(l.q(h)), keys: split(l.k(h)), values: split(l.v(h)), scale: 1 / Float(D / 16).squareRoot(), mask: nil)
                x = x + l.o(a.transposed(0, 2, 1, 3).reshaped(1, T, D))
                x = x + l.down(act(l.up(l.n2(x))))
            }
            return a3(a2(silu(a0(norm(x).reshaped(1, T / 4, D * 4)))))
        }
    }
    private let full: Net, short: Net

    init(url: URL) throws {
        let all = try loadArrays(url: url)
        func net(_ p: String, _ act: @escaping (MLXArray) -> MLXArray) throws -> Net {
            func t(_ n: String) throws -> MLXArray { guard let a = all[p + n] else { throw RoundtableError("MOSS encoder: missing \(p + n)") }; return a }
            func lin(_ n: String) throws -> Linear { Linear(w: try t(n + ".weight"), s: try t(n + ".scales"), q: try t(n + ".biases"), b: all[p + n + ".bias"]) }
            func norm(_ n: String, _ eps: Float = 1e-5) throws -> Norm { Norm(w: try t(n + ".weight"), b: try t(n + ".bias"), eps: eps) }
            return Net(conv1: try t("enc.conv1.weight"), conv1b: try t("enc.conv1.bias"), conv2: try t("enc.conv2.weight"), conv2b: try t("enc.conv2.bias"),
                       places: try t("enc.embed_positions"), layers: try (0..<24).map { i in
                let l = "enc.layers.\(i)."
                return Layer(n1: try norm(l + "self_attn_layer_norm"), n2: try norm(l + "final_layer_norm"), q: try lin(l + "q_proj"), k: try lin(l + "k_proj"),
                             v: try lin(l + "v_proj"), o: try lin(l + "out_proj"), up: try lin(l + "fc1"), down: try lin(l + "fc2"))
            }, norm: try norm("enc.layer_norm"), a0: try lin("ad.l0"), a2: try lin("ad.l2"), a3: try norm("ad.l3", 1e-6), act: act)
        }
        full = try net("full.", { gelu($0) })
        short = try net("win.", { $0 * sigmoid(1.5957691216057308 * ($0 + 0.044715 * $0 * $0 * $0)) })      // the GELU it was distilled with
        eval(Array(all.values))
    }

    /// `mel`: [80 x frames] of a 30 s chunk (silence behind the audio). Returns the first `valid` rows, [valid, 1024].
    func callAsFunction(mel: [Float], frames: Int, valid: Int) -> MLXArray {
        let w = [8, 20, 30].first { Double($0) * 12.5 >= Double(valid) } ?? 30
        let x = MLXArray(mel, [80, frames])[0..., 0..<(100 * w)].transposed().expandedDimensions(axis: 0).asType(.float16)
        let y = (w == 30 ? full : short)(x)[0, 0..<valid]
        eval(y)
        return y
    }
}
