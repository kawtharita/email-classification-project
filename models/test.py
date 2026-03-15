import pandas as pd
import numpy as np
from train import preprocess_text, trained_models, vectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def predict_csv(filepath):
    df = pd.read_csv(filepath)
    df['email'] = df['email'].apply(preprocess_text)
    X = vectorizer.transform(df['email'])

    results = []
    for name, model in trained_models.items():
        if name == "K-Means":
            y_pred = model.predict(X)
        else:
            y_pred = model.predict(X)

        accuracy = accuracy_score(df['label'], y_pred)
        precision = precision_score(df['label'], y_pred)
        recall = recall_score(df['label'], y_pred)
        fscore = f1_score(df['label'], y_pred)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F-score": fscore
        })

    df['prediction'] = y_pred  # Choisis le modèle que tu préfères (ici Naïve Bayes)
    df.to_csv("uploads/predictions.csv", index=False)
    
    return results
