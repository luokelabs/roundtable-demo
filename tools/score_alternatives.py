#!/usr/bin/env python3
"""score_alternatives.py <rtbench alternatives output> <reference.tsv>...

How useful are the alternatives, and where should the `uncertain` threshold be? References: TSV with `id` and `ref`
columns, `id` = audio file name without extension (the format of luoke-bench's voice sets).
Punctuation and case are ignored. A segment is wrong if any of its characters is misaligned with the reference; it is
fixable if one of its alternatives, put in its place, brings the text closer to the reference."""
import csv, json, sys, unicodedata
from difflib import SequenceMatcher
from pathlib import Path


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


def dist(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


refs = {}
for f in sys.argv[2:]:
    rows = [l for l in open(f, encoding="utf-8") if not l.startswith("#")]
    refs.update({r["id"]: norm(r["ref"]) for r in csv.DictReader(rows, delimiter="\t", quoting=csv.QUOTE_NONE)})

lines = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.startswith("{")]
segs, chars, errs, best, n = [], 0, 0, 0, 0
for d in lines:
    ref = refs.get(Path(d["file"]).stem)
    if ref is None:
        continue
    n += 1
    parts = [norm(s["text"]) for s in d["segments"]]
    hyp = "".join(parts)
    ok = [False] * len(hyp)
    for b in SequenceMatcher(None, hyp, ref, autojunk=False).get_matching_blocks():
        ok[b.a:b.a + b.size] = [True] * b.size
    e = dist(hyp, ref); chars += len(ref); errs += e
    at, cur = 0, list(parts)
    for i, (s, p) in enumerate(zip(d["segments"], parts)):
        if not p:
            continue
        wrong = not all(ok[at:at + len(p)]); at += len(p)
        alts = [norm(a["text"]) for a in s["alternatives"]]
        fix = wrong and any(dist("".join(parts[:i] + [a] + parts[i + 1:]), ref) < e for a in alts)
        segs.append((s["prob"], bool(alts), wrong, fix, any(len(a) != len(p) for a in alts)))
        if fix:     # an ideal user picks the best one
            cur[i] = min(alts, key=lambda a: dist("".join(cur[:i] + [a] + cur[i + 1:]), ref))
    best += min(e, dist("".join(cur), ref))

wrong = [s for s in segs if s[2]]; fixable = [s for s in wrong if s[3]]
print(f"{n} files, {chars} characters, {len(segs)} segments")
print(f"text unchanged by alternatives: {sum(d['same'] for d in lines)}/{len(lines)}; with the answer as draft: {sum(d['draftSame'] for d in lines)}/{len(lines)}")
med = lambda k: sorted(d[k] for d in lines)[len(lines) // 2]
print(f"median ms: without {med('plainMs'):.0f}, with {med('ms'):.0f}, with + draft {med('draftMs'):.0f}; mean extra {sum(d['ms'] - d['plainMs'] for d in lines) / len(lines):.1f} ms")
print(f"accuracy {100 * (1 - errs / chars):.2f}%, if every fixable segment is fixed {100 * (1 - best / chars):.2f}%")
print(f"wrong segments {len(wrong)}, fixable {len(fixable)}; segments with alternatives {sum(s[1] for s in segs)}, of which {sum(s[4] for s in segs)} have one of another length")
print("threshold  marked  % of segments  marked and wrong  % of wrong marked  % of fixable marked")
for t in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98):
    m = [s for s in segs if s[1] and s[0] < t]; w = sum(s[2] for s in m); f = sum(s[3] for s in m)
    print(f"{t:9.2f}  {len(m):6d}  {100 * len(m) / len(segs):12.1f}%  {w:16d}  {100 * w / max(1, len(wrong)):16.0f}%  {100 * f / max(1, len(fixable)):18.0f}%")
