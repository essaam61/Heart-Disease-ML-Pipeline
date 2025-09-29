# Heart Disease ML Pipeline

This repository contains a full machine learning pipeline for the UCI Heart Disease dataset:

Features:
- Data preprocessing & cleaning
- Exploratory Data Analysis (EDA)
- PCA for dimensionality reduction
- Feature selection (RandomForest importance, RFE, Chi-square)
- Supervised learning: Logistic Regression, Decision Tree, Random Forest, SVM
- Unsupervised learning: K-Means, Hierarchical Clustering
- Hyperparameter tuning (GridSearchCV & RandomizedSearchCV)
- Model serialization (.pkl)
- Streamlit UI for predictions (optional)

## Structure
```
Heart_Disease_Project/
├── data/                  # put heart_disease.csv here
├── notebooks/             # (optional) Jupyter notebooks
├── scripts/
│   ├── 01_preprocess.py
│   ├── 02_pca_feature_selection.py
│   ├── 03_train_models.py
│   ├── 04_clustering.py
├── models/
│   └── final_model.pkl
├── ui/
│   └── app.py             # Streamlit app
├── requirements.txt
└── README.md
```

## Quick start
1. Place `heart_disease.csv` (UCI Heart Disease dataset) in `data/`
2. Create and activate a virtualenv, then install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Run preprocessing:
   ```bash
   python scripts/01_preprocess.py --input data/heart_disease.csv --out data/cleaned.csv
   ```
4. Train models (this will save `models/final_model.pkl`):
   ```bash
   python scripts/03_train_models.py --input data/cleaned.csv --out models/
   ```
5. Start the Streamlit app:
   ```bash
   streamlit run ui/app.py
   ```
   (Optionally expose via ngrok)

## Notes
- The scripts are written to be self-contained and reproducible.
- The code uses sklearn pipelines to combine preprocessing + model for export.
- If you want Jupyter notebooks, copy the scripts to notebooks and convert to cells.
