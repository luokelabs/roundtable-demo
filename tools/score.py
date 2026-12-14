"""score.py <truth.json> <hyp.json>: diarization error at 10 ms frames, overlaps scored, no forgiveness collar,
best one-to-one mapping of slots to speakers. Truth: own format or NVIDIA's eight_voices_*.json."""
import json, sys
from functools import lru_cache
import numpy as np
d = json.load(open(sys.argv[1])); h = json.load(open(sys.argv[2]))
if isinstance(d, dict): d = [{"speaker": u["actorId"], "start": u["startMs"] / 1000, "end": u["endMs"] / 1000} for u in d["utterances"]]
names = list(dict.fromkeys(u["speaker"] for u in d))
n = int(max([u["end"] for u in d] + [s["end"] for s in h]) * 100) + 2
R = np.zeros((n, len(names)), bool); H = np.zeros((n, 8), bool)
for u in d: R[int(u["start"] * 100):int(u["end"] * 100), names.index(u["speaker"])] = 1
for s in h: H[int(s["start"] * 100):int(s["end"] * 100), s["speaker"]] = 1
O = R.T.astype(int) @ H.astype(int)
@lru_cache(None)
def best(i, used):
    if i == len(names): return 0, ()
    return max([(best(i + 1, used)[0], (None,) + best(i + 1, used)[1])] +
               [(O[i, j] + best(i + 1, used | 1 << j)[0], (j,) + best(i + 1, used | 1 << j)[1]) for j in range(8) if not used >> j & 1],
               key=lambda v: v[0])
hit, m = best(0, 0); r, p = R.sum(1), H.sum(1); tot = r.sum()
miss = np.maximum(r - p, 0).sum(); fa = np.maximum(p - r, 0).sum(); conf = np.minimum(r, p).sum() - hit
print(f"speakers true={len(names)} found={int((H.sum(0) > 0).sum())}  DER={100*(miss+fa+conf)/tot:.1f}%  miss={100*miss/tot:.1f} false={100*fa/tot:.1f} confused={100*conf/tot:.1f}")
print("slot per speaker:", dict(zip(names, m)))
