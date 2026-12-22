# 语音识别的候选字和置信度

给输入法、编辑器用：识别结果除了文字，还能给出每一小段的概率，以及模型当时考虑过的其他写法，用户点一下就能换。演示应用的界面没有用到它，只提供接口。

## 用法

```swift
let asr = try await Transcriber(directory: modelDir)
let r = try await asr.transcribe(samples, alternatives: .init())   // 16 kHz 单声道 Float
for s in r.segments ?? [] where s.uncertain {
    print(s.text, s.prob, s.alternatives.map { "\($0.text) \($0.prob)" })
}
// 雪 0.65 ["血 0.34"]          ← “很可能被雪葬下去。”
```

不传 `alternatives` 就和以前完全一样，`segments` 是 `nil`。可以和流式的 `draft` 一起用。

`AlternativeOptions` 的参数：

| 参数 | 默认 | 含义 |
|---|---|---|
| `topK` | 5 | 每个位置看概率最高的几个 token（含选中的那个） |
| `minProb` | 0.025 | 概率低于它的候选不给 |
| `confidence` | 0.9 | 概率低于它、又有候选的段标成 `uncertain` |

`Transcript.segments` 里每段（`TranscriptSegment`）的字段：

| 字段 | 含义 |
|---|---|
| `text` | 这一段的文字。所有段接起来正好等于 `Transcript.text` |
| `prob` | 在前文确定的情况下，模型给这段文字的概率 |
| `uncertain` | 是否建议提示用户 |
| `alternatives` | 候选 `{text, prob}`，概率从高到低。标点没有候选 |

## 用的时候要注意

- **一段不一定是一个字。** 段按模型的 token 分：中文常是一个字或一个词（“大幅度”），英文是一个词或词的一部分，带着前面的空格，候选也带，直接替换即可。
- **候选可能和原文不一样长**（“敌” → “及其”）。候选只是当前位置的另一种选择，后面的文字没有跟着重新识别，换完可能和后文接不上。只想要稳妥的，可以只留字数相同的候选。
- **没有候选不代表没错。** 模型很有把握地认错时，这里看不出来；漏掉的字也没有对应的段。
- **不含方言用字的规范化**（例如吴语的 格算 / 合算 / 佮算）。这类词表由使用方自己叠加。
- **只有 ANE 解码器支持。** `gpu: true`（MLX，只用来做对比）时 `segments` 始终是 `nil`。

## 原理

解码器每一步本来就给出整个词表（151,936 个）的分数，原来只取最大的一个。现在同一份分数再取前 5 名并算 softmax，所以**模型文件不用换，识别结果也不变**。

- 草稿一次验证多个 token 时，每个被接受的 token 用它前一个位置的分数，被拒绝的不记。
- 生僻字会拆成两三个 token，单个 token 不是完整的字。这时把它们合成一段，概率相乘；候选必须能拼成完整的字才给出。
- “今天”的候选里如果有“今”，只是同一句话的另一种切法，不算候选，去掉。

代码：`Alternatives.swift`（取前几名、拼成段）、`QwenASR.swift` 的 `generate`、`Transcriber.swift`。

## 实测（2026-12-22，Mac M3 Pro，macOS 27.0.1，4 位 + `down_proj` int8）

luoke-bench 语音部分的 300 条真人录音（AISHELL 150、Common Voice 100、ASCEND 中英混说 50），另加 4 条英文示例只查一致性。

- 开和不开，输出的 token 304/304 条完全相同；拿结果当草稿再识别一次，也是 304/304 条相同。
- 每条平均多花 6 ms（不开时中位数 508 ms，每条只测一次）。iPhone 上没测，只确认能编译。
- 这些录音里没有要拆成多个 token 的生僻字（方言用字里多见），那部分只用构造的数据验证过。
- 准确率 95.05%；如果用户把候选里有更好写法的段都换对，是 96.59%。这里的算法只忽略标点和大小写，不能和其他文档的准确率直接比。

共 2867 段，其中 139 段有错，60 段能用候选改好。不同 `confidence` 下：

| `confidence` | 标出的段 | 占全部段 | 其中确实有错 | 覆盖有错的段 | 覆盖能改好的段 |
|---|---:|---:|---:|---:|---:|
| 0.70 | 69 | 2.4% | 37 | 27% | 48% |
| 0.80 | 106 | 3.7% | 55 | 40% | 75% |
| **0.90（默认）** | **147** | **5.1%** | **65** | **47%** | **85%** |
| 0.95 | 182 | 6.3% | 71 | 51% | 92% |
| 0.98 | 200 | 7.0% | 76 | 55% | 100% |

默认值下，每 20 段左右提示一段，提示的里面不到一半真有错。想少打扰用户就用 0.8。这些录音是普通话和中英混说，**方言没测过**，用在方言上要自己重新定阈值。

重跑（在仓库根目录；参考答案是带 `id`、`ref` 两列的 TSV，`id` 是音频文件名）：

```bash
cd Kit && swift build -c release --product rtbench && cd ..
Kit/.build/release/rtbench alternatives Models/asr <音频>... > alternatives.jsonl
python3 tools/score_alternatives.py alternatives.jsonl <参考答案.tsv>...
```

输出每个文件一行 JSON（Core AI 自己也会往里打一行提示，脚本会跳过）。如果加载时报 `nilError`，是 Core AI 的编译缓存失效了：删掉 `~/Library/Caches/coreai-cache/<系统版本号>/rtbench` 再跑，会重新编译。
