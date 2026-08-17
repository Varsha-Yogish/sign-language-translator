import json
import os

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

DATASET_PATH = "sign_language_landmarks.csv"
print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print("Total samples:", len(df))


# --------------------------------------------------
# 2. Separate labels and features
# --------------------------------------------------

feature_columns = [
    column
    for column in df.columns
    if column.startswith("feature_")
]

X = df[feature_columns].values

y = df["label"].values


print("Features:", X.shape)
print("Classes:", sorted(set(y)))


# --------------------------------------------------
# 3. Train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 4. Create KNN classifier
# --------------------------------------------------

model = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance"
)


# --------------------------------------------------
# 5. Train
# --------------------------------------------------

print("\nTraining AI model...")

model.fit(
    X_train,
    y_train
)


print("Training completed.")


# --------------------------------------------------
# 6. Evaluate
# --------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)


print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)


# --------------------------------------------------
# 7. Export training data for browser AI
# --------------------------------------------------

print("\nCreating browser model...")


browser_model = {

    "model_type": "KNN",

    "version": "1.0",

    "n_neighbors": 5,

    "classes": sorted(
        list(set(y))
    ),

    "features": feature_columns,

    "samples": [],

}


# Use the complete dataset for
# the browser-side classifier.

for features, label in zip(
    X,
    y
):

    browser_model["samples"].append({

        "label": str(label),

        "features": [
            float(value)
            for value in features
        ]

    })


# --------------------------------------------------
# 8. Save JSON model
# --------------------------------------------------

output_directory = "../public/models"

os.makedirs(
    output_directory,
    exist_ok=True
)


output_path = (
    output_directory
    + "/sign_model.json"
)


with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        browser_model,
        file
    )


print(
    "\nBrowser AI model saved:"
)

print(
    output_path
)


# --------------------------------------------------
# 9. Save accuracy information
# --------------------------------------------------

evaluation = {

    "accuracy": float(accuracy),

    "total_samples": int(len(df)),

    "training_samples": int(
        len(X_train)
    ),

    "testing_samples": int(
        len(X_test)
    ),

    "classes": sorted(
        list(set(y))
    )

}


evaluation_path = (
    output_directory
    + "/model_evaluation.json"
)


with open(
    evaluation_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        evaluation,
        file,
        indent=2
    )


print(
    "Evaluation saved:"
)

print(
    evaluation_path
)


print("\n==============================")
print("TRAINING FINISHED")
print("==============================")