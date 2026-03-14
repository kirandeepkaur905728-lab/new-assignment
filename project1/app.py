from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load dataset and build a simple sentiment model (based on rating)
DATA_PATH = "flipcart_reviews .csv"
df = pd.read_csv(DATA_PATH, encoding="mac_roman", low_memory=False)

# Clean Rate column and create a binary sentiment label
# Ratings 4-5 -> positive, 1-3 -> negative

df["Rate"] = pd.to_numeric(df["Rate"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
df = df.dropna(subset=["Rate", "Review"])

df["sentiment"] = df["Rate"].apply(lambda x: 1 if x >= 4 else 0)

# Train/test split (for evaluation / future use)
X_train, X_test, y_train, y_test = train_test_split(
    df["Review"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
)

# Vectorize text
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)

# Train classifier
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_vec, y_train)

# A small helper to map output to a readable label
SENTIMENT_LABELS = {1: "Positive", 0: "Negative"}


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    review_text = ""

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()

        if review_text:
            review_vec = vectorizer.transform([review_text])
            pred = model.predict(review_vec)[0]
            proba = model.predict_proba(review_vec)[0]

            prediction = SENTIMENT_LABELS.get(pred, "Unknown")
            confidence = max(proba)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        review_text=review_text,
    )


if __name__ == "__main__":
    app.run(debug=True)
