import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

sns.set_style("whitegrid")

print("Loading data...")
df = pd.read_csv("titanic_dataset.csv")
print(f"Dataset shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())

print("\n" + "=" * 50)
print("PREPROCESSING DATA")
print("=" * 50)

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
target = "Survived"

data = df[features + [target]].copy()

print("\nMissing values before handling:")
print(data.isnull().sum())

data["Age"].fillna(data["Age"].median(), inplace=True)

data["Fare"].fillna(data["Fare"].median(), inplace=True)

data["Embarked"].fillna(data["Embarked"].mode()[0], inplace=True)

print("\nMissing values after handling:")
print(data.isnull().sum())

le_sex = LabelEncoder()
data["Sex"] = le_sex.fit_transform(data["Sex"])

le_embarked = LabelEncoder()
data["Embarked"] = le_embarked.fit_transform(data["Embarked"])

print("\nData after encoding:")
print(data.head())

X = data[features]
y = data[target]

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Survival rate: {y.mean():.2%}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures have been scaled for better neural network performance")

print("\n" + "=" * 50)
print("TRAINING NEURAL NETWORK")
print("=" * 50)

nn_model = MLPClassifier(
    hidden_layer_sizes=(10, 5),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=42,
    verbose=True,
)

nn_model.fit(X_train_scaled, y_train)

print("\nTraining completed!")

print("\n" + "=" * 50)
print("MAKING PREDICTIONS")
print("=" * 50)

y_train_pred = nn_model.predict(X_train_scaled)
y_test_pred = nn_model.predict(X_test_scaled)

y_test_proba = nn_model.predict_proba(X_test_scaled)[:, 1]

print("\n" + "=" * 50)
print("MODEL PERFORMANCE METRICS")
print("=" * 50)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy * 100:.2f}%)")
print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")

print("\nDetailed Classification Report (Test Set):")
print(
    classification_report(
        y_test, y_test_pred, target_names=["Did not survive", "Survived"]
    )
)

print("\n" + "=" * 50)
print("CREATING VISUALIZATIONS")
print("=" * 50)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Neural Network Model Performance", fontsize=16, fontweight="bold")

cm = confusion_matrix(y_test, y_test_pred)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=axes[0, 0],
    xticklabels=["Did not survive", "Survived"],
    yticklabels=["Did not survive", "Survived"],
)
axes[0, 0].set_title("Confusion Matrix")
axes[0, 0].set_ylabel("True Label")
axes[0, 0].set_xlabel("Predicted Label")

accuracies = ["Training", "Testing"]
scores = [train_accuracy, test_accuracy]
colors = ["#2ecc71", "#3498db"]
bars = axes[0, 1].bar(accuracies, scores, color=colors, alpha=0.7, edgecolor="black")
axes[0, 1].set_ylim([0, 1])
axes[0, 1].set_ylabel("Accuracy")
axes[0, 1].set_title("Training vs Testing Accuracy")
axes[0, 1].axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="Random Guess")
for bar in bars:
    height = bar.get_height()
    axes[0, 1].text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
axes[0, 1].legend()

fpr, tpr, _ = roc_curve(y_test, y_test_proba)
roc_auc = auc(fpr, tpr)
axes[1, 0].plot(
    fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})"
)
axes[1, 0].plot(
    [0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess"
)
axes[1, 0].set_xlim([0.0, 1.0])
axes[1, 0].set_ylim([0.0, 1.05])
axes[1, 0].set_xlabel("False Positive Rate")
axes[1, 0].set_ylabel("True Positive Rate")
axes[1, 0].set_title("ROC Curve")
axes[1, 0].legend(loc="lower right")
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].plot(nn_model.loss_curve_, color="#e74c3c", linewidth=2)
axes[1, 1].set_xlabel("Iterations")
axes[1, 1].set_ylabel("Loss")
axes[1, 1].set_title("Training Loss Over Iterations")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("neural_network_results.png", dpi=300, bbox_inches="tight")
print("\nPlot saved as 'neural_network_results.png'")
plt.show()

print("\n" + "=" * 50)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 50)

feature_importance = np.abs(nn_model.coefs_[0]).mean(axis=1)
feature_names = features

plt.figure(figsize=(10, 6))
importance_df = pd.DataFrame(
    {"Feature": feature_names, "Importance": feature_importance}
).sort_values("Importance", ascending=True)

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"],
    color="steelblue",
    edgecolor="black",
)
plt.xlabel("Average Absolute Weight")
plt.title("Feature Importance (Based on Neural Network Weights)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
print("Feature importance plot saved as 'feature_importance.png'")
plt.show()

print("\nFeature Importance Ranking:")
for idx, row in importance_df.iterrows():
    print(f"{row['Feature']:12} : {row['Importance']:.4f}")

print("\n" + "=" * 50)
print("EXAMPLE PREDICTIONS")
print("=" * 50)

sample_indices = np.random.choice(X_test.index, 5, replace=False)
sample_X = X_test.loc[sample_indices]
sample_y_true = y_test.loc[sample_indices]
sample_X_scaled = scaler.transform(sample_X)
sample_y_pred = nn_model.predict(sample_X_scaled)
sample_y_proba = nn_model.predict_proba(sample_X_scaled)

print("\nSample Predictions:")
print("-" * 80)
for idx, (true, pred, proba, features_row) in enumerate(
    zip(sample_y_true, sample_y_pred, sample_y_proba, sample_X.values)
):
    print(f"\nPassenger {idx + 1}:")
    print(
        f"  Features: Pclass={int(features_row[0])}, Sex={'Male' if features_row[1] == 1 else 'Female'}, "
        f"Age={features_row[2]:.0f}, SibSp={int(features_row[3])}, "
        f"Parch={int(features_row[4])}, Fare=${features_row[5]:.2f}"
    )
    print(f"  True Survival: {'Survived' if true == 1 else 'Did not survive'}")
    print(f"  Predicted: {'Survived' if pred == 1 else 'Did not survive'}")
    print(f"  Confidence: {proba[pred]:.2%}")
    print(f"  {'✓ CORRECT' if true == pred else '✗ INCORRECT'}")

print("\n" + "=" * 50)
print("ANALYSIS COMPLETE!")
print("=" * 50)
print(f"\nFinal Test Accuracy: {test_accuracy:.2%}")
print(
    f"This means the model correctly predicted {int(test_accuracy * len(y_test))} "
    f"out of {len(y_test)} passengers"
)
