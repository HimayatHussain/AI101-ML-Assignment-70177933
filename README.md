# AI101 ML Assignment — 70177933

| Student | Roll No. / SAP ID | Section |
|---------|-------------------|---------|
| Himayat Hussain | 70177933 | C |

**Course:** AI-101 Introduction to Artificial Intelligence — Fall 2026
**Instructor:** Dr. Muhammad Awais, AI Architect, Department of Intelligent Systems, The University of Lahore

**Tasks attempted:** A1 (Pool A) · B3 (Pool B) · C2 (Pool C) — one graded task per pool.

This repository contains three graded tasks from the *Training Machine Learning Models
on Three Data Modalities* assignment.

| Pool | Task | Topic | Notebook | Report |
|------|------|-------|----------|--------|
| A (numerical) | **A1** | Breast cancer diagnosis (binary classification) | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [70177933_A1_Report.pdf](A1_Breast_Cancer/report/70177933_A1_Report.pdf) |
| B (numerical + text) | **B3** | E-commerce clothing review star rating (5-class) | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [70177933_B3_Report.pdf](B3_Clothing_Reviews/report/70177933_B3_Report.pdf) |
| C (sequence-to-sequence) | **C2** | XSum abstractive news summarisation | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [70177933_C2_Report.pdf](C2_News_Summarisation/report/70177933_C2_Report.pdf) |

**Repository:** <https://github.com/HimayatHussain/AI101-ML-Assignment-70177933>

## Task summary

- **A1 — Breast cancer diagnosis.** 569 samples × 30 nucleus features. Logistic
  Regression, RBF-SVM, Random Forest and an MLP inside leakage-safe pipelines;
  5-fold stratified tuning; threshold moved until malignant recall ≥ 0.95.
- **B3 — Clothing review star rating.** 22,641 reviews; TF-IDF word/bigram text plus
  age, feedback and product categories; Logistic Regression, Linear SVM and LightGBM;
  structured/text/combined ablation; 5-class vs. 3-class reframing.
  `Recommended IND` is deliberately excluded (label leakage).
- **C2 — XSum summarisation.** Lead-1 baseline, a GRU encoder–decoder with Bahdanau
  attention (greedy and beam decoding), and a fine-tuned `google/t5-efficient-tiny`,
  compared with ROUGE-1/2/L on the same test split.

## Results at a glance

| Task | Best system | Headline test result |
|------|-------------|----------------------|
| A1 | RBF-SVM (C=100, gamma=0.001) | accuracy 0.974, F1 0.963, ROC-AUC 0.996; the OOF threshold 0.474 gives recall 0.952 at precision 1.000 |
| B3 | Logistic Regression (balanced, C=3) | 5-class accuracy 0.626, macro-F1 0.474; 3-class accuracy 0.815, macro-F1 0.628 |
| C2 | T5 (beam 4) | ROUGE-1 0.228, ROUGE-2 0.047, ROUGE-L 0.180 (Lead-1: 0.166 / 0.016 / 0.122) |

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# A1 — no download needed (scikit-learn ships the dataset)
jupyter nbconvert --to notebook --execute --inplace A1_Breast_Cancer/A1_notebook.ipynb

# B3 — download the Kaggle CSV first (see B3_Clothing_Reviews/data/README.md)
jupyter nbconvert --to notebook --execute --inplace B3_Clothing_Reviews/B3_notebook.ipynb

# C2 — the fixed subset and tiny T5 are built first (see the C2 data README)
python C2_News_Summarisation/prepare_xsum.py
jupyter nbconvert --to notebook --execute --inplace C2_News_Summarisation/C2_notebook.ipynb
python C2_News_Summarisation/analyze_c2.py
python C2_News_Summarisation/make_report_figures.py
```

Every notebook fixes the random seed (`SEED = 42`), fits every scaler/encoder/
vectoriser inside a scikit-learn `Pipeline` on the training split only, and writes its
figures to `figures/` and a machine-readable `results/metrics.json`.

## Hardware note (C2)

Pool C was executed on a **CPU-only** machine (8 cores, 7.6 GB RAM, no CUDA). The
assignment's full 20k/1k/1k XSum protocol is not feasible there, so C2 uses a reduced
**3,000 / 250 / 250** target split (train/validation/test), which becomes
**2,998 / 249 / 250** after dropping three rows with a blank article; this is stated
explicitly in the notebook and report. The pretrained comparison model is
**`google/t5-efficient-tiny`** (15.6 M parameters), stored locally for this offline run,
instead of the 242 MB `t5-small`, because the Hugging Face CDN was extremely slow here
(~44–75 KB/s). If `data/t5_model/` is absent, `transformers` downloads the same
checkpoint automatically. This substitution is disclosed in the notebook and report.
Training times are printed by the notebook.

## AI use

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md). Each report also ends with an AI Use
Disclosure section, as required.

## Submission checklist

- [x] A1, B3 and C2 notebooks executed top-to-bottom with `SEED=42` (0 errors).
- [x] One two-page double-column IEEE report per task; A1/B3 spill only the AI Use Disclosure and References to page 3.
- [x] `AI_DISCLOSURE.md`, `requirements.txt`, `.gitignore` and a `data/README.md` per task.
- [x] Large datasets and model checkpoints excluded from git (see `.gitignore`).
- [x] Repository public, with the link in every report header and in this README.
