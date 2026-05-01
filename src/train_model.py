import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.preprocess import clean_text

# load data
df = pd.read_csv("data/social_data.csv")

# clean
df["cleaned"] = df["text"].apply(clean_text)

# 🔥 IMPORTANT CHANGE HERE
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),   # unigrams + bigrams
    max_features=1000
)

X = vectorizer.fit_transform(df["cleaned"])
y = df["sentiment"]

# 🔥 better model settings
model = LogisticRegression(max_iter=300)

model.fit(X, y)

# save
joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("✅ Model retrained with improved features!")