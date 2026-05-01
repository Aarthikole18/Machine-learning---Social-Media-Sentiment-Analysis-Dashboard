import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import sys
import os

# fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocess import clean_text

# load model
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# page config
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

# custom styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🚀 Sentiment Analysis Dashboard")
st.caption("Analyze text emotions using Machine Learning")

option = st.radio("Choose Mode", ["Single Text", "Upload CSV"])

# =======================
# SINGLE TEXT
# =======================
if option == "Single Text":
    col1, col2 = st.columns([2,1])

    with col1:
        text = st.text_area("Enter text")

        if st.button("Analyze"):
            if text.strip() == "":
                st.warning("Enter some text")
            else:
                cleaned = clean_text(text)
                vec = vectorizer.transform([cleaned])
                result = model.predict(vec)[0]

                st.subheader("Prediction")

                if result == "positive":
                    st.success("😊 Positive")
                elif result == "negative":
                    st.error("😡 Negative")
                else:
                    st.info("😐 Neutral")

    with col2:
        if text:
            df = pd.DataFrame({
                "Sentiment": ["positive", "neutral", "negative"],
                "Score": [0,0,0]
            })

            if 'result' in locals():
                df.loc[df['Sentiment'] == result, 'Score'] = 1

            fig = px.bar(df, x="Sentiment", y="Score", title="Prediction Confidence")
            st.plotly_chart(fig, use_container_width=True)

# =======================
# CSV
# =======================
else:
    file = st.file_uploader("Upload CSV (must contain 'text' column)")

    if file:
        df = pd.read_csv(file)

        if 'text' not in df.columns:
            st.error("CSV must contain 'text'")
        else:
            df['cleaned'] = df['text'].apply(clean_text)
            df['prediction'] = model.predict(
                vectorizer.transform(df['cleaned'])
            )

            st.dataframe(df.head())

            col1, col2 = st.columns(2)

            with col1:
                fig1 = px.pie(df, names='prediction', title='Distribution')
                st.plotly_chart(fig1, use_container_width=True)

            with col2:
                count = df['prediction'].value_counts().reset_index()
                count.columns = ['Sentiment', 'Count']

                fig2 = px.bar(count, x='Sentiment', y='Count', title='Counts')
                st.plotly_chart(fig2, use_container_width=True)