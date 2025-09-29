"""03_train_models.py
Train classification models, evaluate, do simple hyperparameter tuning, and save best model pipeline.
Usage:
    python scripts/03_train_models.py --input data/cleaned.csv --out models/
"""
import argparse
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import joblib

def build_baseline_pipelines():
    pipelines = {
        'logreg': Pipeline([('model', LogisticRegression(max_iter=1000))]),
        'dt': Pipeline([('model', DecisionTreeClassifier())]),
        'rf': Pipeline([('model', RandomForestClassifier(n_estimators=100))]),
        'svm': Pipeline([('model', SVC(probability=True))])
    }
    return pipelines

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else None
    print(f"\nModel: {name}")
    print(classification_report(y_test, y_pred))
    if y_proba is not None:
        auc = roc_auc_score(y_test, y_proba)
        print('AUC =', auc)

def main(args):
    df = pd.read_csv(args.input)
    target = args.target
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=42, stratify=y)

    pipelines = build_baseline_pipelines()
    scores = {}
    best_name, best_model, best_auc = None, None, -1

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        # Evaluate
        try:
            y_proba = pipe.predict_proba(X_test)[:,1]
            auc = roc_auc_score(y_test, y_proba)
        except:
            auc = None
        print(f'Finished training {name}, AUC={auc}')
        evaluate_model(name, pipe, X_test, y_test)
        if auc is not None and auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = pipe

    # Basic GridSearch on best model (if found)
    if best_model is not None and best_name == 'rf':
        param_grid = {'model__n_estimators': [100, 200], 'model__max_depth': [None, 5, 10]}
        gs = GridSearchCV(best_model, param_grid, cv=5, scoring='roc_auc')
        gs.fit(X_train, y_train)
        print('Best params from GridSearch:', gs.best_params_)
        best_model = gs.best_estimator_

    # Save best model pipeline
    os.makedirs(args.out, exist_ok=True)
    save_path = os.path.join(args.out, args.filename)
    joblib.dump(best_model, save_path)
    print('Saved best model to', save_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--filename', default='final_model.pkl')
    parser.add_argument('--target', default='target')
    parser.add_argument('--test_size', type=float, default=0.2)
    args = parser.parse_args()
    main(args)
