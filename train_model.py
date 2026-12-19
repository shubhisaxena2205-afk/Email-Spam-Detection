
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("dataset/spam.csv")
df = df.dropna(subset=["label", "email_text", "subject"])

# 2. Prepare text
df["text"] = (
    df["subject"].astype(str) + " " +
    df["email_text"].astype(str)
)

X = df[["text"]]
y = df["label"].astype(int)

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Compare ML models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC()
}

results = []
best_model = None
best_score = 0

for name, classifier in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=10000,
            ngram_range=(1, 2)
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train["text"], y_train)
    predictions = pipeline.predict(X_test["text"])

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n==========", name, "==========")
    print(classification_report(y_test, predictions, zero_division=0))

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_predictions = predictions
        best_name = name

# 5. Save comparison
results_df = pd.DataFrame(results)
print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv("results/model_comparison.csv", index=False)

# 6. Save best model
joblib.dump(best_model, "models/spam_model.pkl")

print("\nBest Model:", best_name)
print("Best F1 Score:", round(best_score, 4))

# 7. Confusion matrix
cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Best Model - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.show()
plt.close()

# 8. Model comparison graph
results_df.set_index("Model").plot(
    kind="bar", figsize=(10, 6)
)
plt.title("ML Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=300)
plt.show()
plt.close()

print("\nMODEL TRAINING COMPLETED!")
print("Saved: models/spam_model.pkl")
print("Saved: results/model_comparison.csv")
