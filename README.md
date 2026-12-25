# 圆桌演示

中文 | [English](README.en.md)

## 运行环境要求

| 项 | 要求 |
|---|---|
| 系统 | iOS 27 / iPadOS 27 / macOS 27 及以上（Core AI 从 27 开始才有） |
| 芯片 | 带神经网络引擎（ANE）的 Apple 芯片：iPhone / iPad 用 A 系列或 M 系列，Mac 用 Apple 芯片（M 系列），不支持 Intel Mac |
| 内存 | iPhone 播放中约 2.0 GB；重装后头两次启动最高到约 3.1 GB，单个应用默认上限约 3.3 GB，建议 8 GB 及以上内存的机型。以上是只有圆桌页时测的；加上整理模型后，转写整理页运行中约 2.4 GB、最高 2.6 GB（签名带 `increased-memory-limit` 权限，重装后头两次启动没单独测） |
| 存储 | 模型约 3.3 GB（要做 GPU 对比再加约 1.5 GB），另需空间放 ANE 首次编译的缓存 |
| 首次启动 | 第一次加载要编译模型，可能要等几分钟；之后启动几秒 |
| 开发工具 | Xcode 27、[xcodegen](https://github.com/yonaskolb/XcodeGen)；iPhone 运行需要自己的开发者签名团队 |
| 已验证的设备 | iPhone 17 Pro Max（iOS 27）、Mac M3 Pro 36 GB（macOS 27）。其他机型没测过 |

8 个座位，谁在说话就亮谁，同时显示他说的是哪种语言、说了什么。Mac 和 iPhone 都能跑，声音只在本机处理，**播到哪里才喂到哪里**（不提前算），和日常用语音识别的情形一样。

<img src="docs/img/phone-8-speakers.png" width="300" alt="iPhone 上 8 人 5 种语言">

实测结果见 [docs/results.md](docs/results.md)。

## 两个模型，同一路声音

| 部分 | 模型 | 跑在哪 |
|---|---|---|
| 谁在说话（最多 8 人） | NVIDIA Nemotron 3 Diarization 的 Core AI 版（权重 int8，100 MB），Mac 和 iPhone 用同一份；流式参数和说话人记忆来自 FluidAudio | ANE |
| 说了什么 + 什么语言 | Qwen3-ASR-1.7B：Core AI 编码器（4 / 6 / 8 位混合查表量化，229 MB，8 秒窗口）+ Core AI 解码器（4 位查表量化，`k_proj` 和 `down_proj` 留 int8，1,069 MB）+ 词嵌入表（fp16，mmap） | ANE |

- 提示里不再强制写 `language Chinese`，模型自己输出 `language X<asr_text>文字`，就得到了语言。
- 边听边出字：每 0.4 秒左右对正在说的这段识别一次，上一次的结果当草稿一次验证（最多 64 个 token），所以反复识别很便宜；一段说完再整段识别一次定稿。
- 说话人模型每 2.56 秒出一块，延迟 2.88 秒。中间每 0.64 秒用同一个模型对已听到的部分先预览一次，所以有人开口约 1.2 秒后座位灯就亮；没人接话时灯会多亮 0.8 秒，免得短暂停顿就闪。预览（浅色条，新声音是虚线圈）之后可能会改；转写和发言时长只用确认后的结果。说话人确认之前，文字先显示“正在判断是谁…”。

### 候选字和置信度（给输入法用）

`transcribe(samples, alternatives: .init())` 会多给出每一小段文字的概率和其他可能的写法，识别结果不变，也不用换模型。界面上没有展示。用法、注意事项和实测见 [docs/asr-alternatives.md](docs/asr-alternatives.md)。

## 转写整理页（Transcribe）

第二个标签页：录音或放示例，边听边转写，同时把口语整理成书面句子（去掉改口、口头禅和重复，数字写成阿拉伯数字）。

- 转写用上面同一个 Qwen3-ASR-1.7B；整理用 Qwen3.5-0.8B（Core AI，前 8 层 8 位、其余 4 位查表量化）。两个模型默认都跑在 ANE。
- 约每 0.3 秒把听到的部分重新转写并整理一次。没说完的半句，整理结果偶尔会多出原话没有的词，说完后会自己改正。
- 整理的提示词是 [docs/tidy-prompt.txt](docs/tidy-prompt.txt)，目前只有英文示例。

iPhone 17 Pro Max 上，4 条英文示例各跑 6 遍（2026-12-21）：

| | 全在 ANE | 全在 GPU（MLX） |
|---|---|---|
| 整理结果正确 | 24/24 | 24/24 |
| 每次转写 / 整理 平均 | 201 / 64 ms | 305 / 112 ms |
| 播完到最终结果 平均 | 0.28 秒 | 0.55 秒 |
| 整机功率 | 5.62 W | 8.39 W |

## 目录

| 路径 | 内容 |
|---|---|
| `App/RoundtableApp.swift` | 应用入口（Mac、iPhone 共用） |
| `Kit/Sources/RoundtableKit/` | 引擎和界面：`Session.swift`（边播边喂的流水线）、`Engine.swift` / `StreamingDiarizer.swift` / `DiarizerModel.swift`（说话人）、`SeatLights.swift`（座位灯）、`Transcriber.swift` / `QwenASR.swift` / `Mel.swift` / `CoreAIRun.swift`（语音识别）、`Alternatives.swift`（候选字和置信度）、`RoundtableView.swift`（圆桌界面）、`TidyView.swift` / `Tidy.swift`（转写整理页）、`AneTree.swift`（整理模型，ANE）、`Qwen35Small.swift` / `MLXASR.swift`（整理和转写的 GPU 版）、`Memory.swift` |
| `Kit/Sources/rtbench/` | 命令行测试：说话人和转写 |
| `Kit/Sources/tidybench/` | 命令行测试：文字整理 |
| `docs/tidy-prompt.txt` | 整理模型的提示词 |
| `tools/make_demo.py` | 用 macOS 语音合成生成多人录音和标准答案 |
| `tools/export_diarizer.py` | 导出说话人模型的 Core AI 版 |
| `tools/score.py` | 算 DER、说话人数和语言对错 |
| `tools/score_alternatives.py` | 统计候选字有多大用、阈值定多少 |
| `docs/asr-alternatives.md` | 候选字和置信度的用法和实测 |
| `docs/results.md` | 实测结果 |

## 怎么跑

需要 Xcode 27（iOS 27 / macOS 27，Core AI 要求）、[xcodegen](https://github.com/yonaskolb/XcodeGen)。

1. **放模型**（不在仓库里，默认需要的共约 3.3 GB）：
   - `Models/diarizer/`（102 MB）：说话人模型，在 [luokelabs/Nemotron-3-Diarization-CoreAI-ANE](https://huggingface.co/luokelabs/Nemotron-3-Diarization-CoreAI-ANE)：`hf download luokelabs/Nemotron-3-Diarization-CoreAI-ANE --local-dir Models/diarizer`。想自己导出，用 `tools/export_diarizer.py`，从 [FluidInference 的 Core ML 版](https://huggingface.co/FluidInference/nemotron-3-diarization-coreml)里的 `Nemotron3Diarizer_fast32.mlmodelc` 生成（需要 torch、coreai-torch、coreai-opt）。
   - `Models/asr/`：`e17m.aimodel`（编码器）、`cai_q4m/`（解码器）、`embed.f16`、`vocab.json`，在 [luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE)（v2）：`hf download luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE --local-dir Models/asr`。编码器和解码器都是 Core AI 格式；旧的 `e17m.mlmodelc` 不再使用，请删掉，否则会一起打包进应用。导出脚本在 [luokelabs/qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane)。
   - `Models/tidy/`：整理模型，按下面的结构放。模型在 [luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE)：`hf download luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE --local-dir Models/tidy/ane --include "lut4_c3p/*" --include embed_tokens_fp16.npy --include tokenizer.json`，再把 `tokenizer.json` 移到 `Models/tidy/`。2026-12-25 起的模型要配这个版本或更新的代码；旧模型仍能用。

     ```
     Models/tidy/
     ├── tokenizer.json
     ├── prompt.txt                  # cp docs/tidy-prompt.txt Models/tidy/prompt.txt
     └── ane/
         ├── embed_tokens_fp16.npy   # 词嵌入表，485 MB
         └── lut4_c3p/               # 446 MB
             ├── manifest.json
             ├── chunk_L00-07.aimodel、chunk_L08-15.aimodel、chunk_L16-23.aimodel
             └── head.aimodel
     ```
   - 只有做 GPU 对比才需要：
     - `Models/tidy/model.safetensors`（404 MB，配 `--tidy-gpu`）：mlx-community 的 Qwen3.5-0.8B 4 位版。
     - `Models/asr/mlx_q4m/`（1.1 GB，配 `--asr-gpu`）：`decoder.safetensors` 和 `quant.json`，自己转换的，4 位、`down_proj` 8 位，也要向维护者要。

     `Models/asr` 和 `Models/tidy` 会整个打包进应用，不做对比就别放这两份。
2. **放示例录音**：`App/Demo/roundtable.wav`（16 kHz 单声道）。我们用的是 NVIDIA 演示页（huggingface.co/spaces/nvidia/nemotron-diarization）的 “GTC Berlin · Five languages”。**该页面没写许可证，所以录音不进仓库，带着它的应用只在自己的设备上演示，不要对外分发。** 也可以用 `tools/make_demo.py` 自己生成。
   转写整理页的示例是 `App/Demo/tidy/1.wav` 到 `4.wav`，同样不进仓库。自己录四句英文放进去就行，按钮名依次是改口、口头禅、重复、数字；缺哪条就少哪个按钮，录音功能不受影响。
3. `xcodegen` 生成工程，打开 `Roundtable.xcodeproj`，选 `Roundtable-iOS` 或 `Roundtable-macOS` 运行。iPhone 要改成自己的签名团队；我们测试时还加了 `com.apple.developer.kernel.increased-memory-limit` 权限，`project.yml` 里没有配，需要自己加。

圆桌页还有第二条流水线 **MOSS + 声纹**：MOSS-Transcribe-Diarize（0.9B，8 位）一个模型直接写出谁说了什么，再用一个小声纹模型（WeSpeaker，CPU）把说过话的人认回原来的座位。模型文件在 [luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE)：

- Mac：`gpu/` 里的文件放进 `Models/moss/`（1.3 GB），圆桌页就多一个切换按钮，MOSS 跑在 GPU。没有这个文件夹就不显示。
- iPhone：`ane/` 里的文件放进 `Models/moss-ane/`（1.4 GB），运行 `Roundtable-MOSS-iOS`。这是单独的应用，只有 MOSS，跑在 ANE。
- 文字约每秒重写一次，最近几行还会变；最多分清 8 个人；切窗口前后（约每分钟一次）更新会慢到 2–5 秒；多种语言混在一起时，MOSS 有时会写错语言，现在每句话会单独再听一遍来纠正，个别词仍可能写错。iPhone 15 Plus 能跑但偏慢：手机热的时候文字最多晚约 9 秒；点停止后先写出最后几句（约 2–6 秒），再校对几秒。转换方法、实测和已知问题见 [moss-transcribe-diarize-ane](https://github.com/luokelabs/moss-transcribe-diarize-ane)。
- 启动参数：`--moss` 一打开就用它，再加 `--only` 就不加载其他模型。`mossbench` 用来跑单个文件。

启动参数：`--autoplay` 放内置示例，`--play <文件>` 放指定录音，`--log` 打印每次识别结果，`--mem` 打印内存，`--mute` 不出声，`--record <文件.wav>` 保存麦克风听到的声音。转写整理页：`--tidy-all` 把示例放两轮，`--tidy-bench <轮数>` 不出声地按实时速度跑示例并记录耗时和功率，`--asr-gpu` / `--tidy-gpu` 把转写 / 整理换到 GPU。

命令行测试：

```bash
cd Kit && swift build -c release && cd ..
Kit/.build/release/rtbench Models/diarizer <音频> out.json Models/asr
python3 tools/score.py <标准答案.json> out.json
```

文字整理的测试要用 xcodebuild 编译（MLX 的 GPU 程序 `swift build` 编不出来）。输入是每个文件一句转写文字；去掉 `ANE=1` 就是 GPU 版：

```bash
cd Kit && xcodebuild -scheme tidybench -destination 'platform=macOS' -configuration Release -derivedDataPath ../build/dd-mac build && cd ..
ANE=1 build/dd-mac/Build/Products/Release/tidybench Models/tidy <文字.txt>
```

## 许可

- Nemotron 3 Diarization：NVIDIA OpenMDW License v1.1；权重和运行库来自 [FluidAudio](https://github.com/FluidInference/FluidAudio)（Apache 2.0，固定在提交 `21da845`）。
- Qwen3-ASR-1.7B：Apache 2.0。
- Qwen3.5-0.8B：以模型发布页的许可为准。
- [MLX Swift](https://github.com/ml-explore/mlx-swift)：MIT。
- 本仓库代码仅限内部使用。
