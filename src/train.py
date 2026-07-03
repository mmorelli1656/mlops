# -*- coding: utf-8 -*-
"""
Created on Wed Jun 24 16:33:05 2026

@author: WKS
"""

import mlflow
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import pandas as pd
import xgboost as xgb

def train(n_estimators=100, max_depth=None):
    df = pd.DataFrame(load_iris(as_frame=True).frame)
    df.to_csv("data/iris.csv", index=False)

    X = df.drop(columns="target")
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", acc)

        # genera e salva la confusion matrix come artifact
        fig, ax = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
        ax.set_title(f"Confusion Matrix (n_estimators={n_estimators}, max_depth={max_depth})")
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        mlflow.sklearn.log_model(model, name="model")

        print(f"Accuracy: {acc:.4f}")
        return model, acc


def train_xgb(n_estimators=100, max_depth=3):
    df = pd.DataFrame(load_iris(as_frame=True).frame)
    X = df.drop(columns="target")
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        mlflow.set_tag("model_type", "xgboost")  # <-- tag per differenziare
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        model = xgb.XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", acc)

        fig, ax = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        mlflow.xgboost.log_model(model, name="model")

        return model, acc
    
if __name__ == "__main__":
    train_xgb()