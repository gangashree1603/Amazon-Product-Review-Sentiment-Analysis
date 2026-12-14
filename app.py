
from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# Load trained model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Actual evaluation metrics
ACCURACY = "90.99%"
F1_SCORE = "0.9101"
PRECISION = "0.91"
RECALL = "0.91"

# Actual confusion matrix
CONFUSION_MATRIX = [
    [4541, 459],
    [442, 4558]
]


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    review = ""

    if request.method == "POST":
        review = request.form.get("review", "").strip()

        if review:
            cleaned_review = clean_text(review)
            review_vector = vectorizer.transform([cleaned_review])
            result = model.predict(review_vector)[0]

            prediction = "Positive" if result == 1 else "Negative"

    return render_template(
        "index.html",
        prediction=prediction,
        review=review,
        accuracy=ACCURACY,
        f1_score=F1_SCORE,
        precision=PRECISION,
        recall=RECALL,
        confusion_matrix=CONFUSION_MATRIX
    )


if __name__ == "__main__":
    app.run(debug=True)
