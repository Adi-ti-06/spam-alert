from flask import Flask, request, jsonify, render_template
import joblib
import os

app = Flask(__name__)

model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    email_text = data.get("text", "").strip()

    if not email_text:
        return jsonify({"error": "No text provided"}), 400

    vec = vectorizer.transform([email_text.lower()])
    prediction = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]

    spam_prob = float(proba[list(model.classes_).index(1)]) * 100
    not_spam_prob = 100 - spam_prob

    return jsonify({
        "prediction": "spam" if prediction == 1 else "not_spam",
        "spam_probability": round(spam_prob, 2),
        "not_spam_probability": round(not_spam_prob, 2),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
