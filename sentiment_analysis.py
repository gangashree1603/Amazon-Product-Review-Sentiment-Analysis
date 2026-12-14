
import pandas as pd

# Load datasets
train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

print("========== DATASET INFORMATION ==========")

print("\nTraining Shape:", train_data.shape)
print("Testing Shape:", test_data.shape)

print("\nColumns:", train_data.columns.tolist())

# Sentiment distribution
print("\n========== SENTIMENT DISTRIBUTION ==========")
print(train_data["class_index"].value_counts())
print("\nPercentage:")
print(train_data["class_index"].value_counts(normalize=True) * 100)

# Missing values
print("\n========== MISSING VALUES ==========")
print(train_data.isnull().sum())
print("\nTest Data:")
print(test_data.isnull().sum())

# Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Training:", train_data.duplicated().sum())
print("Testing:", test_data.duplicated().sum())

# Sample reviews
print("\n========== SAMPLE REVIEWS ==========")
for i in range(3):
    print("\nTitle:", train_data.iloc[i]["review_title"])
    print("Review:", train_data.iloc[i]["review_text"])
    print("Sentiment:", train_data.iloc[i]["class_index"])

print("\n========== ANALYSIS COMPLETED ==========")


import re
import os

CHUNK_SIZE = 50000

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_file(input_file, output_file):
    if os.path.exists(output_file):
        os.remove(output_file)

    total_rows = 0
    first_chunk = True

    for chunk in pd.read_csv(input_file, chunksize=CHUNK_SIZE):
        chunk["review_title"] = chunk["review_title"].fillna("")
        chunk["review_text"] = chunk["review_text"].fillna("")

        combined_text = (
            chunk["review_title"].astype(str) + " " +
            chunk["review_text"].astype(str)
        )

        processed_data = pd.DataFrame({
            "review_text": combined_text.apply(clean_text),
            "sentiment": chunk["class_index"].map({1: 0, 2: 1})
        })

        processed_data.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        total_rows += len(processed_data)
        first_chunk = False
        print(f"Processed {total_rows:,} reviews")

    print(f"Completed: {output_file}")


print("\n========== DATA PREPROCESSING ==========")

preprocess_file("train.csv", "processed_train.csv")
preprocess_file("test.csv", "processed_test.csv")

print("\nPREPROCESSING COMPLETED!")


import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Balanced sampling without loading the entire dataset
def balanced_sample(file, samples_per_class, chunk_size=100000):

    selected = {0: pd.DataFrame(), 1: pd.DataFrame()}

    print(f"\nReading {file}...")

    for i, chunk in enumerate(
        pd.read_csv(file, chunksize=chunk_size)
    ):

        for label in [0, 1]:

            group = chunk[chunk["sentiment"] == label]

            if not group.empty:

                part = group.sample(
                    n=min(len(group), 5000),
                    random_state=42 + i
                )

                selected[label] = pd.concat(
                    [selected[label], part],
                    ignore_index=True
                )

                if len(selected[label]) > samples_per_class:

                    selected[label] = selected[label].sample(
                        n=samples_per_class,
                        random_state=42 + i
                    ).reset_index(drop=True)

        print(f"Read chunk {i + 1}")

    for label in [0, 1]:

        if len(selected[label]) < samples_per_class:
            raise ValueError("Not enough reviews for balanced sampling.")

        selected[label] = selected[label].sample(
            n=samples_per_class,
            random_state=42
        )

    result = pd.concat(
        [selected[0], selected[1]],
        ignore_index=True
    )

    return result.sample(frac=1, random_state=42).reset_index(drop=True)


# Load balanced samples
print("========== LOADING DATA ==========")

train_data = balanced_sample(
    "processed_train.csv", 30000
)

test_data = balanced_sample(
    "processed_test.csv", 5000
)

print("\nTraining samples:", len(train_data))
print("Testing samples:", len(test_data))


# TF-IDF Feature Extraction
print("\n========== TF-IDF FEATURE EXTRACTION ==========")

vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    dtype=np.float32
)

X_train = vectorizer.fit_transform(train_data["review_text"])
X_test = vectorizer.transform(test_data["review_text"])

y_train = train_data["sentiment"]
y_test = test_data["sentiment"]

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)


# Train Machine Learning Model
print("\n========== MODEL TRAINING ==========")

model = LinearSVC(random_state=42)
model.fit(X_train, y_train)

print("Model training completed!")


# Model Evaluation
print("\n========== MODEL EVALUATION ==========")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Negative", "Positive"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


# Save Model and Vectorizer
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel saved successfully!")
print("Vectorizer saved successfully!")

print("\n========== PROJECT TRAINING COMPLETED ==========")


import joblib
import re

# Load trained model and TF-IDF vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


def predict_sentiment(review):

    review = review.lower()
    review = re.sub(r"[^a-z\s]", " ", review)
    review = re.sub(r"\s+", " ", review).strip()

    review_vector = vectorizer.transform([review])

    prediction = model.predict(review_vector)[0]

    if prediction == 1:
        return "Positive"
    else:
        return "Negative"


print("AMAZON REVIEW SENTIMENT PREDICTION")

while True:

    review = input("\nEnter a review (or type exit): ")

    if review.lower() == "exit":
        break

    result = predict_sentiment(review)

    print("Predicted Sentiment:", result)
