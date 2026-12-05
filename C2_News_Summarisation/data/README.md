# C2 — XSum (Extreme Summarisation)

Source: Hugging Face, `EdinburghNLP/xsum`
<https://huggingface.co/datasets/EdinburghNLP/xsum>

`prepare_xsum.py` builds the fixed-seed subset used in this run and writes
`data/xsum_subset.csv` (3,500 rows). It downloads rows through the public
datasets-server API because the Hugging Face CDN was very slow from this network.
The notebook loads that CSV if present; otherwise it calls

```python
from datasets import load_dataset
ds = load_dataset("EdinburghNLP/xsum")   # train / validation / test
```

and draws fixed-seed subsets (default 3,000 / 250 / 250 because the run is
CPU-only; set `CFG["train_n"]`, `CFG["val_n"]`, `CFG["test_n"]` to the full
20,000 / 1,000 / 1,000 protocol on a GPU). Three rows in the cached CSV have a
blank article, so the notebook drops them and the executed split is
**2,998 / 249 / 250** (train/validation/test).

Pretrained model: **`google/t5-efficient-tiny`** (15.6 M parameters), stored in
`data/t5_model/` for this offline run. It replaces `t5-small` (60 M parameters,
242 MB) because the connection to the Hugging Face CDN here was ~44–75 KB/s; the
substitution is disclosed in the notebook and report. On a normal connection,
`transformers` can download `t5-small` instead by changing `CFG["t5_name"]`.

Reproduce the subset with:

```bash
python prepare_xsum.py
```
