#!/usr/bin/env python3
"""Replot compact, single-column versions of the C2 figures for the 2-page report.

This script adds no new results: it reads the *saved* notebook outputs
(`results/metrics.json`) and the fixed XSum subset (`data/xsum_subset.csv`) and
redraws the same statistics at report size.  Run it after `C2_notebook.ipynb`.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
m = json.loads((BASE / "results/metrics.json").read_text())
df = pd.read_csv(BASE / "data/xsum_subset.csv")
test = df[df["split"] == "test"].head(m["split"]["test"])

words = lambda s: len(str(s).split())
art = np.array([words(t) for t in test["document"]])
sm = np.array([words(t) for t in test["summary"]])

plt.rcParams.update({"font.size": 8, "figure.dpi": 220})

# --- Figure 1: length distributions + compression -------------------------
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95))
axes[0].hist(art, bins=30, color="#4c72b0", alpha=0.8, label="Article")
axes[0].hist(sm, bins=30, color="#dd8452", alpha=0.9, label="Summary")
axes[0].set(xlabel="Words", ylabel="Count", title="(a) Lengths (test)")
axes[0].legend(fontsize=6, frameon=False)
axes[1].hist(np.array([words(s) / max(words(a), 1) for s, a in
                       zip(test["summary"], test["document"])]) * 100,
             bins=25, color="#55a868")
axes[1].set(xlabel="Summary / article (%)", ylabel="Count",
            title="(b) Compression ratio")
fig.tight_layout()
fig.savefig(FIG / "figR1_stats.png", bbox_inches="tight")
plt.close(fig)

# --- Figure 2: training curves (Model 1 and Model 2) ----------------------
hist = json.loads((BASE / "results/model1_history.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.30))
ep = np.arange(1, len(hist["train"]) + 1)
axes[0].plot(ep, hist["train"], "o-", ms=2.5, lw=0.9, label="Train")
axes[0].plot(ep, hist["val"], "s--", ms=2.5, lw=0.9, label="Validation")
axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="(a) Model 1")
axes[0].text(5.85, hist["train"][-1] - 0.45, "train", ha="right", va="top", fontsize=6)
axes[0].text(5.85, hist["val"][-1] + 0.28, "val", ha="right", va="bottom", fontsize=6)
axes[0].set_ylim(min(hist["train"]) - 0.6, max(hist["train"]) + 0.5)

curve = m["t5_loss_curve"]
axes[1].plot(np.arange(1, len(curve) + 1), curve, lw=0.7, color="#c44e52")
axes[1].set(xlabel="Step (sampled)", ylabel="Loss",
            title="(b) Model 2 (T5)")
fig.tight_layout()
fig.savefig(FIG / "figR2_loss.png", bbox_inches="tight")
plt.close(fig)

print("wrote", FIG / "figR1_stats.png", "and", FIG / "figR2_loss.png")
