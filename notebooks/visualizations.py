import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Find the main project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Create the outputs folder
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)

# Load and clean the dataset
df = pd.read_csv(PROJECT_ROOT / "dataset" / "creditcard.csv")
df = df.drop_duplicates().reset_index(drop=True)

# Separate input features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load the trained models
models = {
    "Logistic Regression": joblib.load(
        PROJECT_ROOT / "models" / "logistic_regression.joblib"
    ),
    "Random Forest": joblib.load(
        PROJECT_ROOT / "models" / "random_forest.joblib"
    )
}

# --------------------------------
# 1. Class Distribution Graph
# --------------------------------

class_counts = df["Class"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Legitimate", "Fraud"],
    [class_counts[0], class_counts[1]]
)
plt.title("Transaction Class Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.tight_layout()

plt.savefig(OUTPUT_FOLDER / "class_distribution.png")
plt.show()

# --------------------------------
# 1B. Class Distribution Percentage
# --------------------------------

class_percentages = df["Class"].value_counts(normalize=True) * 100

plt.figure(figsize=(7, 5))

plt.bar(
    ["Legitimate", "Fraud"],
    [class_percentages[0], class_percentages[1]]
)

plt.title("Transaction Class Distribution (Percentage)")
plt.xlabel("Transaction Type")
plt.ylabel("Percentage (%)")

plt.tight_layout()

plt.savefig(OUTPUT_FOLDER / "class_distribution_percentage.png")
plt.show()


# --------------------------------
# 2. Confusion Matrices
# --------------------------------

results = {}

for name, model in models.items():

    # Predict test transactions
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    results[name] = report["1"]

    # Create confusion matrix
    matrix = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Legitimate", "Fraud"]
    )

    display.plot()
    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(OUTPUT_FOLDER / (filename + "_confusion_matrix.png"))
    plt.show()

# --------------------------------
# 3. Model Performance Comparison
# --------------------------------

comparison = pd.DataFrame(results).T

comparison = comparison[["precision", "recall", "f1-score"]]

comparison.plot(kind="bar", figsize=(9, 5))

plt.title("Model Performance Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(OUTPUT_FOLDER / "model_comparison.png")
plt.show()

print("\nModel Performance:")
print(comparison)

print("\nAll visualizations saved in the outputs folder!")