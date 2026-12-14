"""Make App/Demo/roundtable.wav: an 8-person Chinese round table spoken by macOS voices, plus its ground truth.
Later turns overlap on purpose (negative gap = starts before the previous speaker ends)."""
import json, pathlib, subprocess, sys, tempfile, wave
import numpy as np

V = ["Tingting", "Grandpa (Chinese (China mainland))", "Meijia", "Rocko (Chinese (China mainland))",
     "Grandma (Chinese (China mainland))", "Reed (Chinese (China mainland))", "Shelley (Chinese (China mainland))",
     "Eddy (Chinese (China mainland))"]
T = [  # speaker, gap before (s), text
    (0, 0.3, "大家好，欢迎来到今天的圆桌会议。我们一共八个人，请大家先简单介绍一下自己负责的部分。"),
    (1, 0.4, "我先来吧。我负责硬件，这个月主要在测试散热和电源，目前一切都比较顺利。"),
    (2, 0.4, "我负责产品设计，最近在整理用户反馈，大家最关心的还是使用起来够不够简单。"),
    (3, 0.4, "我做模型优化，上周把识别速度又提高了一些，内存占用也降下来了。"),
    (4, 0.4, "我负责客户支持，每天都会接到很多电话，有些问题其实写进说明书就可以解决。"),
    (5, 0.4, "我负责测试，现在一共有三百多个用例，每天晚上自动跑一遍。"),
    (6, 0.4, "我负责市场，下个月有两场展会，需要一台可以现场演示的样机。"),
    (7, 0.4, "我负责数据安全，所有的录音都只保存在本地，不会上传到网络。"),
    (0, 0.5, "很好。那我们讨论第一个问题，样机什么时候可以准备好？"),
    (1, 0.3, "硬件这边两个星期就可以，不过我需要提前知道展台的供电情况。"),
    (6, -1.2, "供电没有问题，我明天就把展台的资料发给你。"),
    (3, 0.2, "模型这边下周就能冻结版本，之后只修问题，不再加新功能。"),
    (5, -1.0, "那我需要至少五天时间做完整的回归测试。"),
    (2, 0.3, "演示的流程我来写，尽量控制在三分钟以内，让观众马上就能看懂。"),
    (4, -1.5, "我可以提供几个真实的客户场景，这样会更有说服力。"),
    (7, 0.3, "提醒一下，演示用的录音一定要先得到本人同意。"),
    (0, -0.8, "这一点非常重要，请大家都记下来。"),
    (1, 0.3, "没问题。"), (4, -0.4, "好的，记下了。"), (6, -0.6, "同意，我来准备授权书。"),
    (0, 0.5, "今天就到这里，谢谢大家，我们下周同一时间再见。"),
]
EN = [
 "Hello everyone, and welcome to the round table. There are eight of us today, so please introduce yourself and say what you are working on.",
 "I can start. I look after the hardware. This month we are testing cooling and power, and so far it is going well.",
 "I work on product design. I have been reading customer feedback, and people mostly care about how simple it is to use.",
 "I optimize the models. Last week we made recognition faster again, and memory use came down as well.",
 "I run customer support. We answer a lot of calls, and many of those questions could be solved by a better manual.",
 "I am responsible for testing. We have more than three hundred cases now, and they run every night.",
 "I handle marketing. There are two trade shows next month, and we need a unit that can be demonstrated live.",
 "I look after data security. Every recording stays on the device and nothing is uploaded.",
 "Great. Let us take the first question. When will the demo unit be ready?",
 "Hardware needs two weeks, but I have to know about the power supply at the booth.",
 "Power is not a problem. I will send you the booth details tomorrow.",
 "The model can be frozen next week. After that we only fix bugs.",
 "Then I need at least five days for a full regression test.",
 "I will write the script for the demo and keep it under three minutes.",
 "I can offer a few real customer stories to make it more convincing.",
 "One reminder. Please get consent before using any recording in the demo.",
 "That is very important, so please write it down.",
 "No problem.", "Okay, noted.", "Agreed, I will prepare the consent form.",
 "That is all for today. Thank you, and see you next week at the same time.",
]
ML = [  # one language per speaker: zh en fr de ja ko es it
 (0, 0.3, "大家好，欢迎来到今天的圆桌会议。请每个人用自己的母语介绍一下自己。"),
 (1, 0.4, "Good morning. I am joining from London, and I look after the hardware for this project."),
 (2, 0.4, "Bonjour à tous. Je travaille à Paris et je m'occupe du design du produit."),
 (3, 0.4, "Guten Tag. Ich komme aus Berlin und bin für die Qualitätssicherung verantwortlich."),
 (4, 0.4, "こんにちは。東京から参加しています。お客様のサポートを担当しています。"),
 (5, 0.4, "안녕하세요. 저는 서울에서 일하고 있고, 모델 최적화를 맡고 있습니다."),
 (6, 0.4, "Hola a todos. Trabajo en Madrid y me encargo de las ventas y del marketing."),
 (7, 0.4, "Buongiorno. Io lavoro a Milano e mi occupo della sicurezza dei dati."),
 (0, 0.5, "谢谢大家。第一个问题，样机什么时候可以准备好？"),
 (1, 0.3, "The hardware needs two more weeks, but the power supply still worries me."),
 (3, -1.2, "Danach brauche ich mindestens fünf Tage für alle Tests."),
 (5, 0.3, "모델은 다음 주에 완성할 수 있습니다. 그 다음에는 오류만 수정하겠습니다."),
 (2, -1.0, "Je vais préparer une démonstration de trois minutes, très simple."),
 (6, 0.3, "Perfecto. Tenemos dos ferias el mes que viene y necesitamos una unidad."),
 (4, -1.0, "お客様の実際の事例をいくつか用意します。"),
 (7, 0.3, "Ricordate di chiedere il consenso prima di usare le registrazioni."),
 (0, 0.4, "这一点非常重要。今天就到这里，谢谢大家。"),
 (2, 0.2, "Merci, à bientôt."), (6, -0.5, "Muchas gracias, hasta luego."), (1, -0.5, "Thank you, goodbye."),
]
VOICES = {
 "multilingual": ["Tingting", "Daniel", "Thomas", "Anna", "Kyoko", "Yuna", "Mónica", "Alice"],
 "zh": V,
 # (voice, factor): resampled by `factor`, which moves pitch and timbre together, then sped back to normal pace.
 "zh-distinct": [("Tingting", 1.0), ("Tingting", 0.66), ("Meijia", 1.22), ("Rocko (Chinese (China mainland))", 0.92),
                 ("Meijia", 0.82), ("Reed (Chinese (China mainland))", 1.25), ("Sandy (Chinese (China mainland))", 1.2),
                 ("Meijia", 0.6)],
 "en": ["Samantha", "Daniel", "Karen", "Rishi", "Moira", "Aman", "Tessa", "Fred"],
 "en-same-synth": [f"{n} (English (US))" for n in ("Flo", "Grandpa", "Sandy", "Rocko", "Grandma", "Reed", "Shelley", "Eddy")],
}
mode = sys.argv[3] if len(sys.argv) > 3 else "zh"
V = VOICES[mode] if mode in VOICES else mode.split(",")  # or eight voice names, comma separated (English lines)
if mode == "multilingual": T = ML
elif not mode.startswith("zh"): T = [(s, g, e) for (s, g, _), e in zip(T, EN)]
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
SR = 16000
tmp = pathlib.Path(tempfile.mkdtemp()); clips = []; t = 0.0
for i, (s, gap, text) in enumerate(T):
    f = tmp / f"{i}.wav"
    voice, k = V[s] if isinstance(V[s], tuple) else (V[s], 1.0)
    subprocess.run(["say", "-v", voice, "--data-format=LEI16@16000", "-o", str(f), text], check=True)
    if k != 1.0:
        g = tmp / f"{i}s.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-af", f"asetrate={int(SR * k)},aresample={SR},atempo={1 / k:.4f}", str(g)], check=True)
        f = g
    with wave.open(str(f)) as w: x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    loud = np.flatnonzero(np.abs(x) > 0.01); x = x[loud[0]:loud[-1] + 1]
    x = x / np.sqrt(np.mean(x ** 2)) * 0.06
    start = t + gap; clips.append((s, start, x, text)); t = start + len(x) / SR
mix = np.zeros(int((t + 1) * SR), np.float32)
for s, st, x, _ in clips: mix[int(st * SR):int(st * SR) + len(x)] += x
mix = np.clip(mix, -1, 1)
with wave.open(str(out / "roundtable.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype(np.int16).tobytes())
json.dump([{"speaker": s, "start": round(st, 3), "end": round(st + len(x) / SR, 3), "text": tx} for s, st, x, tx in clips],
          open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(f"{len(mix)/SR:.1f}s, {len(clips)} turns")
