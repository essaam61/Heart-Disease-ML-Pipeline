"""04_clustering.py
Apply K-Means and Hierarchical clustering and compare cluster labels to true labels.
Usage:
    python scripts/04_clustering.py --input data/cleaned.csv
"""
import argparse
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

def main(args):
    df = pd.read_csv(args.input)
    target = args.target
    X = df.drop(columns=[target])
    y = df[target]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # KMeans with elbow heuristic not automated here; try a few k
    for k in [2,3,4,5]:
        km = KMeans(n_clusters=k, random_state=42)
        preds = km.fit_predict(Xs)
        ari = adjusted_rand_score(y, preds)
        print(f'KMeans k={k} ARI vs true labels =', ari)

    # Agglomerative
    agg = AgglomerativeClustering(n_clusters=2)
    preds_agg = agg.fit_predict(Xs)
    print('Agglomerative ARI =', adjusted_rand_score(y, preds_agg))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--target', default='target')
    args = parser.parse_args()
    main(args)
