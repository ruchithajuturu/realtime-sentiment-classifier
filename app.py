"""
app.py
------
Flask web app that loads the trained sentiment model and serves real-time
predictions through a simple web form and a /predict JSON API endpoint.
"""

from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

# Load trained model + vectorizer once at startup (fast, real-time inference after this)
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


def predict_sentiment(text: str) -> dict:
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    confidence = round(max(probabilities) * 100, 2)
    return {"sentiment": prediction, "confidence": confidence}


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    user_text = ""
    if request.method == "POST":
        user_text = request.form.get("text", "")
        if user_text.strip():
            result = predict_sentiment(user_text)
    return render_template("index.html", result=result, user_text=user_text)


@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "No text provided"}), 400
    return jsonify(predict_sentiment(text))


if __name__ == "__main__":
    app.run(debug=True)
