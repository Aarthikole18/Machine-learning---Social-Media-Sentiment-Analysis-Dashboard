import joblib
from src.preprocess import clean_text

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

text = "I love this app"
cleaned = clean_text(text)

print("Cleaned:", cleaned)

vec = vectorizer.transform([cleaned])
print("Prediction:", model.predict(vec))