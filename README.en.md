# Roundtable Demo

[中文](README.md) | English

## Requirements

| Item | Requirement |
|---|---|
| OS | iOS 27 / iPadOS 27 / macOS 27 or later (Core AI starts at 27) |
| Chip | Apple silicon with a Neural Engine (ANE): A-series or M-series iPhone / iPad, M-series Mac. Intel Macs are not supported |
| Memory | About 2.0 GB on iPhone during playback; the first two launches after a reinstall peak at about 3.1 GB. The default per-app limit is about 3.3 GB, so a device with 8 GB or more is recommended. These numbers were measured with the Roundtable page only. With the tidy model added, the Transcribe page uses about 2.4 GB while running and peaks at 2.6 GB (signed with the `increased-memory-limit` entitlement; the first two launches after a reinstall were not measured separately) |
| Storage | About 3.3 GB of models (about 1.5 GB more for the GPU comparison), plus room for the cache of the first ANE compile |
| First launch | The models are compiled on first load, which can take a few minutes; later launches take a few seconds |
| Tools | Xcode 27 and [xcodegen](https://github.com/yonaskolb/XcodeGen); running on iPhone needs your own signing team |
| Tested devices | iPhone 17 Pro Max (iOS 27) and Mac M3 Pro 36 GB (macOS 27). Nothing else has been tested |

Eight seats at a table: whoever is speaking lights up, along with the language they are speaking and what they said. It runs on Mac and iPhone, and audio is processed only on the device. **Audio is fed to the models only as it plays** (nothing is computed ahead), just like everyday live speech recognition.

<img src="docs/img/phone-8-speakers.png" width="300" alt="8 speakers in 5 languages on iPhone">

Measured results are in [docs/results.md](docs/results.md) (in Chinese).

## Two models, one audio stream

| Part | Model | Runs on |
|---|---|---|
| Who is speaking (up to 8 people) | NVIDIA Nemotron 3 Diarization on Core AI (int8 weights, 100 MB), the same file on Mac and iPhone; streaming settings and speaker memory come from FluidAudio | ANE |
| What was said, and in which language | Qwen3-ASR-1.7B: Core AI encoder (mixed 4 / 6 / 8-bit lookup tables, 229 MB, 8-second window) + Core AI decoder (4-bit lookup-table quantization, `k_proj` and `down_proj` kept at int8, 1,069 MB) + embedding table (fp16, mmap) | ANE |

- The prompt no longer forces `language Chinese`. The model writes `language X<asr_text>text` itself, which gives us the language.
- Live text: the current utterance is recognized again about every 0.4 s. The previous result is used as a draft and verified in one pass (up to 64 tokens), so repeating the work is cheap. When the utterance ends, it is recognized once more in full for the final text.
- The speaker model outputs a block every 2.56 s with a latency of 2.88 s. In between, every 0.64 s, the same model previews the audio heard so far, so the seat lights come on about 1.2 s after someone starts talking; they stay on for another 0.8 s unless somebody else speaks, so short pauses do not make them flicker. Previews (pale bars, dashed ring for a new voice) may still change; only confirmed results are used for the transcript and talk times. Until a speaker is confirmed, the text is shown under "Working out who…".

### Alternatives and confidence (for input methods)

`transcribe(samples, alternatives: .init())` also returns, for each small piece of text, its probability and what else it could have been:

```swift
let r = try await asr.transcribe(samples, alternatives: .init())
for s in r.segments ?? [] where s.uncertain { print(s.text, s.prob, s.alternatives) }
```

The recognized text does not change and no new model is needed. ANE only; the demo UI does not show it. An alternative may differ in length from the text it replaces, and what follows is not recognized again. Details and measurements are in [docs/asr-alternatives.md](docs/asr-alternatives.md) (in Chinese).

## Transcribe page

The second tab. Record or play a sample: it transcribes as you listen and turns speech into clean written sentences (self-corrections, fillers and repeats are removed, numbers become digits).

- Transcription uses the same Qwen3-ASR-1.7B as above; tidying uses Qwen3.5-0.8B (Core AI, 8-bit in the first 8 layers, 4-bit lookup tables in the rest). Both run on the ANE by default.
- What has been heard so far is transcribed and tidied again about every 0.3 s. On an unfinished sentence the tidied text sometimes contains words that were not said; it corrects itself once the sentence is complete.
- The tidy prompt is [docs/tidy-prompt.txt](docs/tidy-prompt.txt). It has English examples only for now.

On iPhone 17 Pro Max, 4 English samples, 6 runs each (2026-12-21):

| | All on ANE | All on GPU (MLX) |
|---|---|---|
| Correct tidied results | 24/24 | 24/24 |
| Average per transcription / tidy | 201 / 64 ms | 305 / 112 ms |
| Average from end of playback to final result | 0.28 s | 0.55 s |
| Whole-device power | 5.62 W | 8.39 W |

## Layout

| Path | Contents |
|---|---|
| `App/RoundtableApp.swift` | App entry point (shared by Mac and iPhone) |
| `Kit/Sources/RoundtableKit/` | Engine and UI: `Session.swift` (the feed-as-it-plays pipeline), `Engine.swift` / `StreamingDiarizer.swift` / `DiarizerModel.swift` (speakers), `SeatLights.swift` (seat lights), `Transcriber.swift` / `QwenASR.swift` / `Mel.swift` / `CoreAIRun.swift` (speech recognition), `Alternatives.swift` (alternatives and confidence), `RoundtableView.swift` (Roundtable UI), `TidyView.swift` / `Tidy.swift` (Transcribe page), `AneTree.swift` (tidy model on the ANE), `Qwen35Small.swift` / `MLXASR.swift` (GPU versions of tidying and transcription), `Memory.swift` |
| `Kit/Sources/rtbench/` | Command-line test: speakers and transcription |
| `Kit/Sources/tidybench/` | Command-line test: tidying |
| `docs/tidy-prompt.txt` | Prompt for the tidy model |
| `tools/make_demo.py` | Generates multi-speaker recordings and reference answers with macOS speech synthesis |
| `tools/export_diarizer.py` | Exports the Core AI version of the speaker model |
| `tools/score.py` | Scores DER, speaker count and language |
| `tools/score_alternatives.py` | Measures how useful the alternatives are and helps pick the threshold |
| `docs/asr-alternatives.md` | Alternatives and confidence: usage and measurements (in Chinese) |
| `docs/results.md` | Measured results |

## Running it

You need Xcode 27 (iOS 27 / macOS 27, required by Core AI) and [xcodegen](https://github.com/yonaskolb/XcodeGen).

1. **Add the models** (not in the repository; about 3.3 GB for the default setup):
   - `Models/diarizer/` (102 MB): the speaker model, from [luokelabs/Nemotron-3-Diarization-CoreAI-ANE](https://huggingface.co/luokelabs/Nemotron-3-Diarization-CoreAI-ANE): `hf download luokelabs/Nemotron-3-Diarization-CoreAI-ANE --local-dir Models/diarizer`. To export it yourself, run `tools/export_diarizer.py` on `Nemotron3Diarizer_fast32.mlmodelc` from [FluidInference's Core ML version](https://huggingface.co/FluidInference/nemotron-3-diarization-coreml) (needs torch, coreai-torch and coreai-opt).
   - `Models/asr/`: `e17m.aimodel` (encoder), `cai_q4m/` (decoder), `embed.f16` and `vocab.json`, from [luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE) (v2): `hf download luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE --local-dir Models/asr`. Encoder and decoder are both Core AI; delete an old `e17m.mlmodelc`, which is no longer used and would still be bundled. The export scripts are in [luokelabs/qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane).
   - `Models/tidy/`: the tidy model, laid out as below. The model is at [luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE): `hf download luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE --local-dir Models/tidy/ane --include "lut4_c3p/*" --include embed_tokens_fp16.npy --include tokenizer.json`, then move `tokenizer.json` to `Models/tidy/`. Models from 2026-12-25 on need this version of the code or later; older models still work.

     ```
     Models/tidy/
     ├── tokenizer.json
     ├── prompt.txt                  # cp docs/tidy-prompt.txt Models/tidy/prompt.txt
     └── ane/
         ├── embed_tokens_fp16.npy   # embedding table, 485 MB
         └── lut4_c3p/               # 446 MB
             ├── manifest.json
             ├── chunk_L00-07.aimodel, chunk_L08-15.aimodel, chunk_L16-23.aimodel
             └── head.aimodel
     ```
   - Only needed for the GPU comparison:
     - `Models/tidy/model.safetensors` (404 MB, for `--tidy-gpu`): the 4-bit Qwen3.5-0.8B from mlx-community.
     - `Models/asr/mlx_q4m/` (1.1 GB, for `--asr-gpu`): `decoder.safetensors` and `quant.json`. We converted these ourselves (4-bit, `down_proj` 8-bit); ask the maintainers for them too.

     `Models/asr` and `Models/tidy` are bundled into the app as whole folders, so leave these two out unless you are comparing.
2. **Add the sample recordings**: `App/Demo/roundtable.wav` (16 kHz mono). We use "GTC Berlin · Five languages" from NVIDIA's demo page (huggingface.co/spaces/nvidia/nemotron-diarization). **That page states no license, so the recording is not in the repository. Use an app that contains it only for demos on your own devices, and do not distribute it.** You can also generate your own with `tools/make_demo.py`.
   The Transcribe page samples are `App/Demo/tidy/1.wav` to `4.wav`, also not in the repository. Record four English sentences of your own and put them there; the buttons are named Self-correction, Fillers, Repeats and Numbers, in that order. A missing file only means one button fewer; recording still works.
3. Run `xcodegen` to generate the project, open `Roundtable.xcodeproj`, and run `Roundtable-iOS` or `Roundtable-macOS`. For iPhone, change to your own signing team. In our tests we also added the `com.apple.developer.kernel.increased-memory-limit` entitlement; it is not set in `project.yml`, so add it yourself.

On the Mac the Roundtable page can switch to a second pipeline, **MOSS + voiceprint**: MOSS-Transcribe-Diarize (0.9B, 8-bit, MLX on the GPU) writes who said what in one go, and a small voice model (WeSpeaker, Core ML, CPU) gives a returning speaker their seat back. It needs `Models/moss/` (1.3 GB: `encoder.safetensors`, `decoder.safetensors`, `quant.json`, `vocab.json`, `speaker.mlmodelc`); without that folder the switch is hidden. The files are the `gpu/` folder of [luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE). On the iPhone, `Roundtable-MOSS-iOS` is an app of its own with MOSS on the Neural Engine; put the `ane/` folder in `Models/moss-ane/`. Conversion, measurements and known limits: [moss-transcribe-diarize-ane](https://github.com/luokelabs/moss-transcribe-diarize-ane). `--moss` starts with it, `--moss --only` also leaves the other models out, and `mossbench` runs it on a file. Text is redone every second or so, so recent lines may still change; at most 8 people are told apart. The language label is worked out from the words. After a language in Latin letters MOSS tends to spell Japanese or Korean in Latin letters too; such a turn is heard once more on its own when it is over, which puts the text right.

Launch arguments: `--autoplay` plays the bundled sample, `--play <file>` plays a given recording, `--log` prints every recognition result, `--mute` plays without sound, `--record <file.wav>` keeps what the microphone heard, and `--mem` prints memory use. For the Transcribe page: `--tidy-all` plays the samples twice, `--tidy-bench <rounds>` runs them silently at real-time speed and records timing and power, and `--asr-gpu` / `--tidy-gpu` move transcription / tidying to the GPU.

Command-line test:

```bash
cd Kit && swift build -c release && cd ..
Kit/.build/release/rtbench Models/diarizer <audio> out.json Models/asr
python3 tools/score.py <reference.json> out.json
```

The tidy test has to be built with xcodebuild (`swift build` cannot build MLX's GPU programs). Each input file holds one transcribed sentence; drop `ANE=1` for the GPU version:

```bash
cd Kit && xcodebuild -scheme tidybench -destination 'platform=macOS' -configuration Release -derivedDataPath ../build/dd-mac build && cd ..
ANE=1 build/dd-mac/Build/Products/Release/tidybench Models/tidy <text.txt>
```

## License

- Nemotron 3 Diarization: NVIDIA OpenMDW License v1.1. The weights and runtime come from [FluidAudio](https://github.com/FluidInference/FluidAudio) (Apache 2.0, pinned to commit `21da845`).
- Qwen3-ASR-1.7B: Apache 2.0.
- Qwen3.5-0.8B: see the license on the model's release page.
- [MLX Swift](https://github.com/ml-explore/mlx-swift): MIT.
- The code in this repository is for internal use only.
