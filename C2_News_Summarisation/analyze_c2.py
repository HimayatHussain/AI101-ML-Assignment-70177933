#!/usr/bin/env python3
"""Supplementary analysis for the C2 report.

Uses only the executed notebook's saved artefacts:
  * results/metrics.json  (ROUGE, examples, config)
  * data/xsum_subset.csv  (the fixed subset the notebook trained on)
  * C2_notebook.ipynb     (the printed 20-reference/T5 inspection block)

It writes results/extra_analysis.json with:
  * truncation cost (how much of the reference content lies beyond token 400)
  * repetition statistics of Model 1's five saved summaries
No model is retrained and no metric is recomputed differently from the notebook.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
m = json.loads((BASE / "results/metrics.json").read_text())
cfg = m["config"]
df = pd.read_csv(BASE / "data/xsum_subset.csv")
test = df[df["split"] == "test"].head(m["split"]["test"]).reset_index(drop=True)

TOK = re.compile(r"[a-z0-9']+")


def toks(s):
    return TOK.findall(str(s).lower())


def content(s):
    stop = set("a an the of to in on for and or is are was were be been it its this that "
               "with as at by from has have had will would could should not but".split())
    return {w for w in toks(s) if w not in stop and len(w) > 2}


max_src = cfg["max_src_tokens"]
art_tokens = [toks(d) for d in test["document"]]
truncated = [len(t) > max_src for t in art_tokens]
cost_rows = []
for d, s, tt in zip(test["document"], test["summary"], art_tokens):
    full = content(d)
    head = content(" ".join(tt[:max_src]))
    cs = content(s)
    if not cs:
        continue
    cost_rows.append({
        "truncated": len(tt) > max_src,
        "coverage_full": len(cs & full) / len(cs),
        "coverage_head": len(cs & head) / len(cs),
    })
cost = pd.DataFrame(cost_rows)
trunc_cost = {
    "max_src_tokens": max_src,
    "pct_articles_truncated": float(np.mean(truncated) * 100),
    "mean_summary_unigram_coverage_full": float(cost["coverage_full"].mean()),
    "mean_summary_unigram_coverage_first400": float(cost["coverage_head"].mean()),
    "mean_coverage_lost": float((cost["coverage_full"] - cost["coverage_head"]).mean()),
    "pct_truncated_with_lost_content": float(
        (cost.loc[cost["truncated"], "coverage_full"] -
         cost.loc[cost["truncated"], "coverage_head"] > 0).mean() * 100),
}

# Repetition in the five saved Model-1 outputs.
rep = []
for e in m["examples"]:
    t = toks(e["model1"])
    bigrams = list(zip(t, t[1:]))
    rep.append({
        "tokens": len(t),
        "distinct_token_ratio": len(set(t)) / max(len(t), 1),
        "repeated_bigrams": len(bigrams) - len(set(bigrams)),
        "bigram_repeat_rate": (len(bigrams) - len(set(bigrams))) / max(len(bigrams), 1),
        "text": e["model1"],
    })
repetition = {
    "n_examples": len(rep),
    "mean_tokens": float(np.mean([r["tokens"] for r in rep])),
    "mean_distinct_token_ratio": float(np.mean([r["distinct_token_ratio"] for r in rep])),
    "mean_bigram_repeat_rate": float(np.mean([r["bigram_repeat_rate"] for r in rep])),
    "examples": rep,
}

out = {"truncation": trunc_cost, "model1_repetition": repetition}
(BASE / "results/extra_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2)[:1500])
