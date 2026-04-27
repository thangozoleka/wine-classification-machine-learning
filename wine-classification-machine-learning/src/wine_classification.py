import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")


def evaluate_model(model, X_test, y_test, model_name, target_names, feature_names, output_dir):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    accuracy = model.score(X_test, y_test)

    print(f"\n=== {model_name} Evaluation ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=target_names))

    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=target_names, yticklabels=target_names)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{model_name.lower().replace(' ', '_')}_confusion_matrix.png", dpi=300)
    plt.close()

    if hasattr(model, "feature_importances_"):
        feature_imp = pd.Series(model.feature_importances_, index=feature_names)
        plt.figure(figsize=(8, 5))
        feature_imp.nlargest(10).sort_values().plot(kind="barh")
        plt.title(f"Top 10 Feature Importances - {model_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{model_name.lower().replace(' ', '_')}_feature_importance.png", dpi=300)
        plt.close()

    if y_pred_proba is not None:
        plt.figure(figsize=(7, 5))

        for i in range(len(target_names)):
            fpr, tpr, _ = roc_curve((y_test == i).astype(int), y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{target_names[i]} AUC = {roc_auc:.2f}")

        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curves - {model_name}")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{model_name.lower().replace(' ', '_')}_roc_curve.png", dpi=300)
        plt.close()

    return accuracy


def main():
    os.makedirs("outputs/figures", exist_ok=True)

    wine = load_wine()
    X = wine.data
    y = wine.target
    feature_names = wine.feature_names
    target_names = wine.target_names

    df = pd.DataFrame(X, columns=feature_names)
    df["Wine"] = y
    df["Wine_Type"] = df["Wine"].map({
        0: target_names[0],
        1: target_names[1],
        2: target_names[2]
    })

    print("=== Dataset Overview ===")
    print(f"Dataset shape: {X.shape}")
    print(f"Number of features: {len(feature_names)}")
    print(f"Target classes: {target_names}")
    print(df["Wine_Type"].value_counts())

    print("\n=== Missing Values ===")
    print(df.isnull().sum())

    plt.figure(figsize=(6, 5))
    df["Wine_Type"].value_counts().plot(kind="bar")
    plt.title("Wine Class Distribution")
    plt.xlabel("Wine Type")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/figures/class_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 8))
    correlation_matrix = df.iloc[:, :-2].corr()
    sns.heatmap(correlation_matrix, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/figures/correlation_heatmap.png", dpi=300)
    plt.close()

    X = df.drop(["Wine", "Wine_Type"], axis=1)
    y = df["Wine"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Decision Tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "scaled": False
        },
        "Support Vector Machine": {
            "model": SVC(probability=True, random_state=42),
            "scaled": True
        },
        "K-Nearest Neighbors": {
            "model": KNeighborsClassifier(),
            "scaled": True
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "scaled": False
        }
    }

    accuracies = {}
    cv_scores = {}

    for name, details in models.items():
        model = details["model"]
        use_scaled = details["scaled"]

        if use_scaled:
            model.fit(X_train_scaled, y_train)
            accuracy = evaluate_model(
                model,
                X_test_scaled,
                y_test,
                name,
                target_names,
                feature_names,
                "outputs/figures"
            )
            scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        else:
            model.fit(X_train, y_train)
            accuracy = evaluate_model(
                model,
                X_test,
                y_test,
                name,
                target_names,
                feature_names,
                "outputs/figures"
            )
            scores = cross_val_score(model, X_train, y_train, cv=5)

        accuracies[name] = accuracy
        cv_scores[name] = scores.mean()

    comparison_df = pd.DataFrame({
        "Model": list(accuracies.keys()),
        "Accuracy": list(accuracies.values()),
        "Cross_Validation_Score": list(cv_scores.values())
    }).sort_values("Accuracy", ascending=False)

    comparison_df.to_csv("outputs/model_comparison.csv", index=False)

    print("\n=== Model Comparison ===")
    print(comparison_df)

    plt.figure(figsize=(10, 5))
    plt.bar(comparison_df["Model"], comparison_df["Accuracy"])
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=45)
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig("outputs/figures/model_accuracy_comparison.png", dpi=300)
    plt.close()

    best_model = comparison_df.iloc[0]

    print("\n=== Summary ===")
    print(f"Best model: {best_model['Model']}")
    print(f"Best accuracy: {best_model['Accuracy']:.4f}")
    print("Wine classification analysis completed successfully.")


if __name__ == "__main__":
    main()