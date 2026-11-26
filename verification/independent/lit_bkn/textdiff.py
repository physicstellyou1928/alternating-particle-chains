#!/usr/bin/env python3
"""Word-level comparison of Section 2 ("Setting and statement of main results")
between two pdftotext extractions (arXiv v3 vs journal, or v2 vs v3).
Usage: textdiff.py A.txt B.txt
Only prints differing word runs (after crude normalisation of ligatures,
hyphenation and whitespace), so formula-extraction noise is visible but bounded.
"""
import difflib, re, sys, unicodedata

def section2(path):
    t = open(path, encoding="utf-8", errors="replace").read()
    t = unicodedata.normalize("NFKC", t)
    # strip journal running heads / page marks
    t = re.sub(r"\n\s*123\s*\n", "\n", t)
    t = re.sub(r"Note on Crystallization for Alternating Particle Chains\s+\d+", " ", t)
    t = re.sub(r"\d+\s+L\. Bétermin et al\.", " ", t)
    i = t.find("Setting and")
    j = t.find("Proofs", i + 10)
    # second occurrence of 'Proofs' header (the first may be in a TOC)
    s = t[i:j]
    s = s.replace("-\n", "")
    words = re.findall(r"[A-Za-z]{2,}", s)
    return [w.lower() for w in words]

a, b = section2(sys.argv[1]), section2(sys.argv[2])
print(f"words: {sys.argv[1]}={len(a)}  {sys.argv[2]}={len(b)}")
sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
print(f"similarity ratio: {sm.ratio():.4f}")
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        continue
    ctx = " ".join(a[max(0, i1 - 6):i1])
    print(f"[{tag}] ...{ctx} | A: {' '.join(a[i1:i2])!r} | B: {' '.join(b[j1:j2])!r}")
