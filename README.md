# 圆桌演示

8 个座位，谁在说话就亮谁，同时显示他说的是哪种语言、说了什么。Mac 和 iPhone 都能跑，声音只在本机处理，**播到哪里才喂到哪里**（不提前算），和日常用语音识别的情形一样。

<img src="docs/img/phone-8-speakers.png" width="300" alt="iPhone 上 8 人 5 种语言">

实测结果见 [docs/results.md](docs/results.md)。

## 两个模型，同一路声音

| 部分 | 模型 | 跑在哪 |
|---|---|---|
| 谁在说话（最多 8 人） | NVIDIA Nemotron 3 Diarization，FluidAudio 的 Core ML 版。Mac 用 `fast32`（193 MB），iPhone 用 `fast32-split-w8a8`（97 MB，int8） | ANE |
| 说了什么 + 什么语言 | Qwen3-ASR-1.7B：编码器 Core ML（fp16，606 MB，8 秒窗口）+ 解码器 Core AI（4 位查表量化，`down_proj` 留 int8，992 MB）+ 词嵌入表（fp16，mmap） | ANE |

- 提示里不再强制写 `language Chinese`，模型自己输出 `language X<asr_text>文字`，就得到了语言。
- 边听边出字：每 0.4 秒左右对正在说的这段识别一次，上一次的结果当草稿一次验证（最多 64 个 token），所以反复识别很便宜；一段说完再整段识别一次定稿。
- 说话人模型每 2.56 秒出一块，延迟 2.88 秒，所以座位灯比文字晚约 3 秒；在它判断出来之前，文字先显示“正在判断是谁…”。

## 目录

| 路径 | 内容 |
|---|---|
| `App/RoundtableApp.swift` | 应用入口（Mac、iPhone 共用） |
| `Kit/Sources/RoundtableKit/` | 引擎和界面：`Session.swift`（边播边喂的流水线）、`Engine.swift`（说话人）、`Transcriber.swift` / `QwenASR.swift` / `Mel.swift` / `CoreAIRun.swift`（语音识别）、`RoundtableView.swift`（界面）、`Placement.swift`（查模型跑在 ANE/GPU/CPU 哪里）、`Memory.swift` |
| `Kit/Sources/rtbench/` | 命令行测试 |
| `tools/make_demo.py` | 用 macOS 语音合成生成多人录音和标准答案 |
| `tools/score.py` | 算 DER、说话人数和语言对错 |
| `docs/results.md` | 实测结果 |

## 怎么跑

需要 Xcode 27（iOS 27 / macOS 27，Core AI 要求）、[xcodegen](https://github.com/yonaskolb/XcodeGen)。

1. **放模型**（不在仓库里，共约 2.4 GB）：
   - `Models/mac/`：[FluidInference 的 Nemotron 3 Diarization Core ML](https://huggingface.co/FluidInference) 里的 `Nemotron3Diarizer_fast32.mlmodelc` 和 `learnable_sil_emb.bin`。
   - `Models/ios/`：同一处的 `Nemotron3Diarizer_s32_split_w8a8.mlmodelc`、`learnable_sil_emb.bin`、`pre_encode_proj_t.bin`。
   - `Models/asr/`：`e17m.mlmodelc`（编码器）、`cai_q4m/`（Core AI 解码器）、`embed.f16`、`vocab.json`。这是 ANE 评测时自己导出的，导出脚本和过程见研究记录（luoke-research-private）和 mini 上的 `~/lk-asr-ane/`。
2. **放示例录音**：`App/Demo/roundtable.wav`（16 kHz 单声道）。我们用的是 NVIDIA 演示页（huggingface.co/spaces/nvidia/nemotron-diarization）的 “GTC Berlin · Five languages”。**该页面没写许可证，所以录音不进仓库，带着它的应用只在自己的设备上演示，不要对外分发。** 也可以用 `tools/make_demo.py` 自己生成。
3. `xcodegen` 生成工程，打开 `Roundtable.xcodeproj`，选 `Roundtable-iOS` 或 `Roundtable-macOS` 运行。iPhone 要改成自己的签名团队。

启动参数：`--autoplay` 放内置示例，`--play <文件>` 放指定录音，`--log` 打印每次识别结果，`--placement` 打印模型实际跑在 ANE / GPU / CPU 的哪里，`--mem` 打印内存。

命令行测试：

```bash
cd Kit && swift build -c release && cd ..
Kit/.build/release/rtbench Models/mac fast32 all <音频> out.json Models/asr
python3 tools/score.py <标准答案.json> out.json
```

## 许可

- Nemotron 3 Diarization：NVIDIA OpenMDW License v1.1；Core ML 转换和运行库来自 [FluidAudio](https://github.com/FluidInference/FluidAudio)（Apache 2.0，固定在提交 `21da845`）。
- Qwen3-ASR-1.7B：Apache 2.0。
- 本仓库代码仅限内部使用。
