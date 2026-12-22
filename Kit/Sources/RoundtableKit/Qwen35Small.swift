// Qwen3.5-0.8B (mlx-community 4-bit) on the GPU with MLX Swift, written out by hand so the state can be saved and put
// back: 18 Gated DeltaNet layers (conv state + recurrent state, which cannot be trimmed) and 6 full-attention layers
// (KV rows; arrays are immutable, so a saved state is just the arrays and their length).
// Same math as mlx_lm/models/qwen3_5.py + gated_delta.py (float32 recurrent state).
import Foundation
import MLX
import MLXNN

final class Qwen35Small {
    struct QL {
        let w: MLXArray, s: MLXArray, b: MLXArray
        func callAsFunction(_ x: MLXArray) -> MLXArray { quantizedMM(x, w, scales: s, biases: b, transpose: true, groupSize: 64, bits: 4) }
    }
    struct Lin { let qkv, z, a, b, out: QL; let conv, aLog, dtBias, norm: MLXArray }
    struct Att { let q, k, v, o: QL; let qn, kn: MLXArray }
    struct Layer { let lin: Lin?; let att: Att?; let gate, up, down: QL; let inN, postN: MLXArray }

    /// Per layer: conv + recurrent state (DeltaNet) or keys + values (attention).
    struct State { var a: [MLXArray?]; var b: [MLXArray?]; var offset: Int }

    static let H = 1024, NK = 16, NV = 16, DK = 128, DV = 128, KD = NK * DK, VD = NV * DV, CONV = KD * 2 + VD
    static let NH = 8, NKV = 2, HD = 256, ROPE = 64

    let layers: [Layer]
    let embW: MLXArray, embS: MLXArray, embB: MLXArray, norm: MLXArray
    var state: State

    init(url: URL) throws {
        let w = try loadArrays(url: url)
        func t(_ n: String) throws -> MLXArray {
            guard let a = w["language_model.model." + n] else { throw RoundtableError("0.8B: missing \(n)") }
            return a
        }
        func ql(_ n: String) throws -> QL { QL(w: try t(n + ".weight"), s: try t(n + ".scales"), b: try t(n + ".biases")) }
        var ls: [Layer] = []
        for i in 0..<24 {
            let p = "layers.\(i)."
            let linear = (i + 1) % 4 != 0
            let lin = linear ? Lin(qkv: try ql(p + "linear_attn.in_proj_qkv"), z: try ql(p + "linear_attn.in_proj_z"),
                                   a: try ql(p + "linear_attn.in_proj_a"), b: try ql(p + "linear_attn.in_proj_b"),
                                   out: try ql(p + "linear_attn.out_proj"), conv: try t(p + "linear_attn.conv1d.weight"),
                                   aLog: try t(p + "linear_attn.A_log"), dtBias: try t(p + "linear_attn.dt_bias"),
                                   norm: try t(p + "linear_attn.norm.weight")) : nil
            let att = linear ? nil : Att(q: try ql(p + "self_attn.q_proj"), k: try ql(p + "self_attn.k_proj"),
                                         v: try ql(p + "self_attn.v_proj"), o: try ql(p + "self_attn.o_proj"),
                                         qn: try t(p + "self_attn.q_norm.weight"), kn: try t(p + "self_attn.k_norm.weight"))
            ls.append(Layer(lin: lin, att: att, gate: try ql(p + "mlp.gate_proj"), up: try ql(p + "mlp.up_proj"),
                            down: try ql(p + "mlp.down_proj"), inN: try t(p + "input_layernorm.weight"),
                            postN: try t(p + "post_attention_layernorm.weight")))
        }
        layers = ls
        embW = try t("embed_tokens.weight"); embS = try t("embed_tokens.scales"); embB = try t("embed_tokens.biases")
        norm = try t("norm.weight")
        state = State(a: Array(repeating: nil, count: 24), b: Array(repeating: nil, count: 24), offset: 0)
        eval(ls.flatMap { l in [l.gate.w, l.up.w, l.down.w] })
    }

    func reset() { state = State(a: Array(repeating: nil, count: 24), b: Array(repeating: nil, count: 24), offset: 0) }

    /// Runs `ids` after the current state and returns the argmax after every position.
    func forward(_ ids: [Int]) -> [Int] {
        let L = ids.count
        let idx = MLXArray(ids.map { Int32($0) })
        var h = dequantized(embW[idx], scales: embS[idx], biases: embB[idx], groupSize: 64, bits: 4).reshaped(1, L, Self.H)
        for (i, l) in layers.enumerated() {
            let x = MLXFast.rmsNorm(h, weight: l.inN, eps: 1e-6)
            h = h + (l.lin != nil ? deltaNet(x, l.lin!, i) : attention(x, l.att!, i))
            let y = MLXFast.rmsNorm(h, weight: l.postN, eps: 1e-6)
            h = h + l.down(silu(l.gate(y)) * l.up(y))
        }
        h = MLXFast.rmsNorm(h, weight: norm, eps: 1e-6)
        let logits = quantizedMM(h, embW, scales: embS, biases: embB, transpose: true, groupSize: 64, bits: 4)
        let am = argMax(logits[0], axis: -1)
        eval(am, state.a.compactMap { $0 }, state.b.compactMap { $0 })
        state.offset += L
        return am.asArray(Int32.self).map { Int($0) }
    }

    private func attention(_ x: MLXArray, _ a: Att, _ i: Int) -> MLXArray {
        let L = x.dim(1)
        let qg = a.q(x).reshaped(1, L, Self.NH, 2 * Self.HD)
        var q = qg[.ellipsis, ..<Self.HD]
        let gate = qg[.ellipsis, Self.HD...].reshaped(1, L, Self.NH * Self.HD)
        var k = a.k(x).reshaped(1, L, Self.NKV, Self.HD)
        var v = a.v(x).reshaped(1, L, Self.NKV, Self.HD).transposed(0, 2, 1, 3)
        q = MLXFast.rmsNorm(q, weight: a.qn, eps: 1e-6).transposed(0, 2, 1, 3)
        k = MLXFast.rmsNorm(k, weight: a.kn, eps: 1e-6).transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(q, dimensions: Self.ROPE, traditional: false, base: 1e7, scale: 1, offset: state.offset)
        k = MLXFast.RoPE(k, dimensions: Self.ROPE, traditional: false, base: 1e7, scale: 1, offset: state.offset)
        if let pk = state.a[i], let pv = state.b[i] { k = concatenated([pk, k], axis: 2); v = concatenated([pv, v], axis: 2) }
        state.a[i] = k; state.b[i] = v
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / 16, mask: L > 1 ? .causal : .none)
            .transposed(0, 2, 1, 3).reshaped(1, L, Self.NH * Self.HD)
        return a.o(o * sigmoid(gate))
    }

    private func deltaNet(_ x: MLXArray, _ p: Lin, _ i: Int) -> MLXArray {
        let L = x.dim(1)
        let qkv = p.qkv(x)
        let z = p.z(x).reshaped(1, L, Self.NV, Self.DV)
        let b = p.b(x), a = p.a(x)
        let convState = state.a[i] ?? MLXArray.zeros([1, 3, Self.CONV], dtype: x.dtype)
        let convIn = concatenated([convState, qkv], axis: 1)
        state.a[i] = convIn[0..., (convIn.dim(1) - 3)...]
        let c = silu(conv1d(convIn, p.conv, groups: Self.CONV))
        let inv = 1 / Float(Self.DK).squareRoot(), eps = 1e-6 * inv * inv
        var q = c[.ellipsis, ..<Self.KD].reshaped(1, L, Self.NK, Self.DK)
        var k = c[.ellipsis, Self.KD ..< (2 * Self.KD)].reshaped(1, L, Self.NK, Self.DK)
        let v = c[.ellipsis, (2 * Self.KD)...].reshaped(1, L, Self.NV, Self.DV)
        let ones = MLXArray.ones([Self.DK], dtype: x.dtype)
        q = MLXFast.rmsNorm(q, weight: ones, eps: eps) * (inv * inv)
        k = MLXFast.rmsNorm(k, weight: ones, eps: eps) * inv
        let beta = sigmoid(b)
        let g = exp(-exp(p.aLog.asType(.float32)) * softplus(a + p.dtBias))
        let s = state.b[i] ?? MLXArray.zeros([1, Self.NV, Self.DV, Self.DK], dtype: .float32)
        let r = Self.kernel([q, k, v, g, beta, s, MLXArray(Int32(L))],
                            template: [("InT", x.dtype), ("StT", DType.float32), ("Dk", Self.DK), ("Dv", Self.DV), ("Hk", Self.NK), ("Hv", Self.NV)],
                            grid: (32, Self.DV, Self.NV), threadGroup: (32, 4, 1),
                            outputShapes: [[1, L, Self.NV, Self.DV], s.shape], outputDTypes: [x.dtype, .float32])
        state.b[i] = r[1]
        let o = MLXFast.rmsNorm(r[0], weight: p.norm, eps: 1e-6) * silu(z)
        return p.out(o.reshaped(1, L, Self.VD))
    }

    // Gated delta rule, one thread group per (head, 4 value rows); same kernel as mlx_lm gated_delta.py (no mask).
    static let kernel = MLXFast.metalKernel(name: "lk_gated_delta_step", inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
                                            outputNames: ["y", "state_out"], source: """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) { state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]); }
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) { y[dv_idx] = static_cast<InT>(out); }
          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) { o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]); }
        """)
}
