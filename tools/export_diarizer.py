"""Makes the Core AI speaker model from the fp16 weights inside FluidAudio's Core ML one. Needs torch, coreai_torch, coreai_opt.

    export_diarizer.py <Nemotron3Diarizer_fast32.mlmodelc> <nemotron3_fast32_int8.aimodel>

The network is rebuilt in the shape the ANE wants: channels first, linears as 1x1 convolutions, 3-D attention. A direct
translation of the original layout gave wrong results in int8 and was four times slower in fp16. Weights are int8 per
channel, activations fp16. Input: [speaker cache | fifo | chunk] embeddings, packed to the left of 340 frames.
"""
import re, shutil, struct, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

src, out = sys.argv[1], sys.argv[2]
T, D, NH, HD, NL = 340, 512, 8, 64, 31

# ---- weights: constants of the Core ML program, by name ------------------------------------------------------------
mil = open(f"{src}/model.mil").read(); blob = np.memmap(f"{src}/weights/weight.bin", np.uint8, "r")
def read_blob(shape, off):       # 64-byte record: sentinel, dtype, size in bytes, data offset
    magic, _, size, data = struct.unpack("<IIQQ", bytes(blob[off:off + 24]))
    assert magic == 0xDEADBEEF and size == np.prod(shape) * 2, (hex(magic), size, shape)
    return np.frombuffer(blob[data:data + size], np.float16).reshape(shape).astype(np.float32)
W = {}
for l in mil.split("\n"):
    m = re.match(r"\s*tensor<fp16, \[[\d, ]*\]> (\w+)_to_fp16 = const\(\)\[", l)
    b = m and re.search(r'val = tensor<fp16, \[([\d, ]*)\]>\(BLOBFILE\(path = tensor<string, \[\]>\("[^"]*"\), offset = tensor<uint64, \[\]>\((\d+)\)\)\)', l)
    if b: W[m[1]] = read_blob([int(x) for x in b[1].split(",")], int(b[2]))
    elif m and (v := re.search(r"val = tensor<fp16, \[\d+\]>\(\[(.*?)\]\)", l)): W[m[1]] = np.array([float.fromhex(x) for x in v[1].split(",")], np.float32)   # short ones are written out
BIAS = {m[2]: m[1] for m in re.finditer(r"= linear\(bias = (\w+)_to_fp16, weight = (\w+)_to_fp16,", mil)}   # all-zero ones share one tensor
par = lambda a: nn.Parameter(torch.tensor(a), requires_grad=False)

# ---- model; x is (1, channels, 1, frames) --------------------------------------------------------------------------
class Lin(nn.Module):             # rows: part of the outputs, to split qkv
    def __init__(s, n, rows=slice(None)):
        super().__init__(); a, b = W[n + "_weight"][rows], W[BIAS[n + "_weight"]]
        s.m = nn.Conv2d(a.shape[1], a.shape[0], 1, bias=False); s.m.weight = par(a[:, :, None, None])
        s.b = par(b[rows].reshape(1, -1, 1, 1)) if np.abs(b).max() > 0 else None
    def forward(s, x): x = s.m(x); return x if s.b is None else x + s.b
class Norm(nn.Module):
    def __init__(s, n): super().__init__(); s.g, s.b = (par(W[f"{n}_{k}"].reshape(1, -1, 1, 1)) for k in ("weight", "bias"))
    def forward(s, x):
        x = x - x.mean(1, keepdim=True); m = x.abs().amax(1, keepdim=True).clamp_min(1e-3); x = x / m    # x*x stays inside fp16
        return x * torch.rsqrt((x * x).mean(1, keepdim=True) + 1e-5 / (m * m)) * s.g + s.b
class Layer(nn.Module):
    def __init__(s, i):
        super().__init__(); p = f"model_encoder_layers_{i}_"
        s.n1, s.n2, s.o, s.f0, s.f3 = Norm(p + "norm1"), Norm(p + "norm2"), Lin(p + "attn_out_proj"), Lin(p + "ffn_net_0"), Lin(p + "ffn_net_3")
        s.q, s.k, s.v = (Lin(p + "attn_w_qkv", slice(j * D, j * D + D)) for j in range(3))
    def forward(s, x, cos, sin, bias):
        h = s.n1(x); heads = lambda t: t.reshape(NH, HD, T).transpose(1, 2)
        rope = lambda t: t * cos + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * sin
        q, k, v = rope(heads(s.q(h))) * 0.125, rope(heads(s.k(h))), heads(s.v(h))
        a = torch.softmax(q @ k.transpose(1, 2) + bias, -1) @ v
        x = x + s.o(a.transpose(1, 2).reshape(1, D, 1, T))
        return x + s.f3(F.gelu(s.f0(s.n2(x))))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); p = "model_sortformer_modules_"
        s.inn, s.fin, s.L = Norm("model_encoder_embed_norm"), Norm("model_encoder_final_norm"), nn.ModuleList(Layer(i) for i in range(NL))
        s.ep, s.h1, s.h2 = Lin(p + "encoder_proj"), Lin(p + "first_hidden_to_hidden"), Lin(p + "single_hidden_to_spks")
        s.up = nn.Conv2d(192, 1536, (1, 3), padding=(0, 1))
        s.up.weight, s.up.bias = par(W[p + "subpixel_upsample_weight"][:, :, None]), par(W[p + "subpixel_upsample_bias"])
        f = 10000.0 ** (-torch.arange(0, HD, 2).float() / HD); a = torch.arange(T)[:, None] * torch.cat([f, f])
        s.register_buffer("cos", torch.cos(a)[None]); s.register_buffer("sin", torch.sin(a)[None])
    def forward(s, x, bias, mask):
        x = s.inn(x.reshape(1, T, 1, D).permute(0, 3, 2, 1)); bias = bias.reshape(1, 1, T)
        for l in s.L: x = l(x, s.cos, s.sin, bias)
        x = s.up(s.ep(s.fin(x))).reshape(1, 8, 192, T).permute(0, 2, 3, 1)                        # (1, 192, T, 8 sub-frames)
        p = torch.sigmoid(s.h2(F.relu(s.h1(F.relu(x))))) * mask.reshape(1, 1, T, 1)               # (1, 8 speakers, T, 8)
        return p.mean(3).transpose(1, 2), p.permute(0, 2, 3, 1).reshape(1, T * 8, 8)              # 80 ms and 10 ms frames

import coreai_torch
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_opt.coreai_utils.common import CompressionGranularity, DType
from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
h = torch.float16
with torch.no_grad():
    ep = torch.export.export(Net().eval().half(), (torch.randn(1, T, D, dtype=h), torch.zeros(1, 1, 1, T, dtype=h), torch.ones(1, T, 1, dtype=h)), strict=False)
    ep = ep.run_decompositions(coreai_torch.get_decomp_table()); cast_to_16_bit_precision(ep)
    cv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    cv.add_exported_program(ep, input_names=["packed", "attn_bias", "output_mask"], output_names=["speaker_preds", "speaker_preds_10ms"], entrypoint_name=f"t{T}")
    prog = quantize_weights(cv.to_coreai(), dtype=DType.INT8, granularity=CompressionGranularity.PER_CHANNEL, weight_num_threshold=30000)
    prog.optimize(); shutil.rmtree(out, ignore_errors=True); prog.save_asset(Path(out))
