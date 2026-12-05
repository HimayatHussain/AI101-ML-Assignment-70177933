# B3 — Women's E-Commerce Clothing Reviews

Source: Kaggle, `nicapotato/womens-ecommerce-clothing-reviews`
<https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews>

Download the CSV and place it at `data/clothing_reviews.csv`.

With the Kaggle CLI (needs `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews \
    --unzip -p data/
mv "data/Womens Clothing E-Commerce Reviews.csv" data/clothing_reviews.csv
```

or without credentials:

```python
import kagglehub, shutil, os
p = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
shutil.copy(os.path.join(p, "Womens Clothing E-Commerce Reviews.csv"),
            "data/clothing_reviews.csv")
```

Expected file: 23,486 rows × 11 columns, 8.4 MB. `Recommended IND` is **not** used as
an input (it is filled at the same time as the rating and would leak the label).
