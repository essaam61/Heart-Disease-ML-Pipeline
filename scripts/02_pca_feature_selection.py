"""02_pca_feature_selection.py
Perform PCA analysis and basic feature selection (RandomForest feature importances + RFE).
Usage:
    python scripts/02_pca_feature_selection.py --input data/cleaned.csv --out data/pca_transformed.csv
"""
import argparse
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

def main(args):
    df = pd.read_csv(args.input)
    target = args.target
    if target not in df.columns:
        raise SystemExit(f"Target column '{target}' not found in input CSV")
    X = df.drop(columns=[target])
    y = df[target]

    # PCA: scale already expected
    pca = PCA(n_components=min(X.shape[1], 10))
    X_pca = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_.cumsum()
    print('Explained variance by component (cumulative):', explained)

    # Save top components as dataframe
    n_comp = int(np.searchsorted(explained, args.variance_threshold) + 1)
    n_comp = max(1, min(n_comp, X_pca.shape[1]))
    print(f"Selecting {n_comp} principal components to retain {args.variance_threshold*100}% variance.")
    df_pca = pd.DataFrame(X_pca[:, :n_comp], columns=[f'PC{i+1}' for i in range(n_comp)])
    df_pca[target] = y.values
    df_pca.to_csv(args.out, index=False)
    print('PCA-transformed data saved to', args.out)

    # RandomForest feature importances
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print('Top 10 feature importances:\n', importances.head(10).to_string())

    # RFE with a small estimator (LogisticRegression by default via sklearn)
    from sklearn.linear_model import LogisticRegression
    sel = RFE(estimator=LogisticRegression(max_iter=1000), n_features_to_select=min(10, X.shape[1]))
    sel.fit(X, y)
    selected = X.columns[sel.support_].tolist()
    print('RFE selected features:', selected)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--target', default='target')
    parser.add_argument('--variance_threshold', type=float, default=0.95, help='cumulative variance threshold to keep')
    args = parser.parse_args()
    main(args)
