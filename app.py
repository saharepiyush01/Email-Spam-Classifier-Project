import streamlit as st
import pickle
import nltk
import string

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📩"
)

@st.cache_resource
def download_nltk_resources():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

download_nltk_resources()

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Text preprocessing
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []

    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


# Load trained model and vectorizer
BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / 'vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open(BASE_DIR / 'model.pkl', 'rb') as f:
    model = pickle.load(f)


# User interface
st.title("📩 SMS Spam Classifier")

st.write("Detect spam messages using Machine Learning and NLP.")

input_sms = st.text_area(
    "Enter your SMS message",
    placeholder="Type your message here..."
)

if st.button("Predict", type="primary"):

    if not input_sms.strip():
        st.warning("Please enter a message.")

    else:
        # Step 1: Preprocessing
        transformed_sms = transform_text(input_sms)

        # Step 2: Vectorization
        vector_input = tfidf.transform([transformed_sms])

        # Step 3: Prediction
        result = model.predict(vector_input)[0]

        # Step 4: Display result
        if result == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Not Spam")

st.divider()

st.caption("Developed by Piyush Sahare")
st.caption("M.Tech CSE | IIIT Delhi")
st.caption("TF-IDF + Multinomial Naive Bayes")
