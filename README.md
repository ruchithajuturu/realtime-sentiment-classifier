# Real-Time Sentiment Analysis Web App

A beginner/entry-level **AI / Machine Learning** project that trains a text
sentiment classifier (Positive / Negative / Neutral) using scikit-learn and
serves it through a live Flask web app — so a user can type any sentence and
get an instant, real-time prediction.

## Why this project
- Covers the full ML workflow: data prep → feature engineering (TF-IDF) →
  model training → evaluation → saving the model → real-time inference via
  a web API.
- Uses classic, resume-appropriate entry-level ML tools: scikit-learn,
  TF-IDF vectorization, Logistic Regression — no heavy deep learning
  infrastructure needed.
- Deployed as a simple Flask app so predictions happen **in real time** the
  moment a user submits text — this is the "real-time execution" piece.

## Real-Time Process of Execution

```
 ┌────────────────┐   ┌────────────────────┐   ┌───────────────────┐
 │ sentiment_data. │-->│  train_model.py     │-->│  model.pkl          │
 │ csv (labeled)   │   │ (TF-IDF + LogReg)   │   │ vectorizer.pkl       │
 └────────────────┘   └────────────────────┘   └───────────────────┘
                                                          │
                                                          ▼
                                              ┌────────────────────────┐
                                              │        app.py           │
                                              │  Flask web server       │
                                              │  User types a sentence  │
                                              │  -> model predicts      │
                                              │     instantly (real-time)│
                                              └────────────────────────┘
```

Step-by-step execution flow:
1. **Prepare Data** – `sentiment_data.csv` contains labeled example
   sentences (Positive / Negative / Neutral). You can expand this dataset
   with more real examples (e.g., product reviews, tweets) any time.
2. **Train the Model** – `train_model.py` loads the CSV, converts text into
   numeric features using **TF-IDF vectorization**, trains a **Logistic
   Regression** classifier, evaluates accuracy on a held-out test set, and
   saves both the trained model and vectorizer to disk (`model.pkl`,
   `vectorizer.pkl`) using `joblib`.
3. **Real-Time Inference** – `app.py` is a Flask web server that loads the
   saved model at startup. When a user submits text through the web form
   (or hits the `/predict` API endpoint), the app vectorizes the input and
   returns the predicted sentiment **instantly** — this is the real-time
   execution component of the project.

## How to run it

```bash
pip install -r requirements.txt

# Step 1: train the model (creates model.pkl + vectorizer.pkl)
python train_model.py

# Step 2: launch the real-time web app
python app.py
```

Then open `http://127.0.0.1:5000` in your browser, type any sentence, and
get an instant sentiment prediction.

Or call the API directly:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely love this product, it works great!"}'
```

## Tech stack
Python, scikit-learn, pandas, Flask, joblib, HTML/CSS (simple front end)

## Note on the dataset
`sentiment_data.csv` (1000+ labeled sentences) is template-generated for
learning purposes, so accuracy on it will look very high. For a stronger
resume story, swap in a real-world labeled dataset (e.g., IMDB reviews,
Amazon product reviews, or Twitter sentiment datasets from Kaggle) — the
code in `train_model.py` and `app.py` will work unchanged.

## Project Structure
```
realtime-sentiment-classifier/
├── sentiment_data.csv
├── train_model.py
├── app.py
├── templates/
│   └── index.html
├── requirements.txt
├── README.md
└── .gitignore
```
