"""Build the fixed-seed XSum subset used by C2_notebook.ipynb.

The Hugging Face CDN is very slow from some networks, so this script pulls only
the required rows through the public datasets-server API and caches them as
data/xsum_subset.csv.  The notebook loads this file if it exists and otherwise
falls back to `datasets.load_dataset("EdinburghNLP/xsum")`.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = {"train": 3000, "validation": 250, "test": 250}
API = ("https://datasets-server.huggingface.co/rows?"
       "dataset=EdinburghNLP%2Fxsum&config=default&split={split}&offset={off}&length=100")


def fetch(url, tries=6):
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"failed: {url}") from last


def total(split):
    return int(fetch(API.format(split=split, off=0))["num_rows_total"])


def main():
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.RandomState(SEED)
    rows, meta = [], {"seed": SEED, "source": "EdinburghNLP/xsum", "splits": {}}
    for split, n in N.items():
        n_total = total(split)
        blocks = (n + 99) // 100
        starts = rng.choice(np.arange(0, max(n_total - 100, 1), 100),
                            size=blocks, replace=False)
        got = 0
        for off in sorted(int(s) for s in starts):
            data = fetch(API.format(split=split, off=off))
            for item in data["rows"]:
                if got >= n:
                    break
                r = item["row"]
                rows.append({"split": split, "document": r["document"],
                             "summary": r["summary"]})
                got += 1
            time.sleep(0.15)
        meta["splits"][split] = {"available": n_total, "used": got}
        print(f"{split}: {got} rows from {n_total}")
    df = pd.DataFrame(rows).drop_duplicates(subset=["document", "summary"])
    df.to_csv(out_dir / "xsum_subset.csv", index=False)
    (out_dir / "xsum_subset_meta.json").write_text(json.dumps(meta, indent=2))
    print("saved", out_dir / "xsum_subset.csv", df.shape)


if __name__ == "__main__":
    main()
