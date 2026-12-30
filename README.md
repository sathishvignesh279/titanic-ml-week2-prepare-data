# Week 2 — Prepare the Titanic Dataset

Leak-free data preprocessing pipeline preparing the Titanic dataset for supervised machine learning.

- **Google Colab:** `[YOUR_COLAB_LINK]`
- **GitHub Repo:** `https://github.com/sathishvignesh279/titanic-ml-week2-prepare-data`

## Files
- `week2_prepare_data.ipynb` — Standalone Colab/Jupyter notebook
- `week2_prepare_data.py` — Standalone Python script
- `Week_2_Prepare_Data.docx` — Submission report (`.docx`)
- `requirements.txt` — Minimal dependencies (`pandas`, `numpy`, `seaborn`, `scikit-learn`)

## Run Locally
```bash
pip install -r requirements.txt
python week2_prepare_data.py
```

## Preprocessing Steps
1. Feature selection (7 non-redundant columns: `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`)
2. Stratified 80/20 train/test split (`712` train / `179` unseen test rows)
3. Median imputation for `age` (train median: `28.5` yrs)
4. Mode imputation for `embarked` (train mode: `'S'`)
5. One-hot encoding for `sex` and `embarked` (`drop='first'`)
6. `StandardScaler` on `age`, `sibsp`, `parch`, `fare` (fit on train only)
