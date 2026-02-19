import pandas as pd
import numpy as np
import nltk
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
from PIL import Image
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# -------------------- LOAD CSV -------------------- #
def load_data():
    df = pd.read_csv("IndiUrban.csv")

    # Convert image_url → Images if exists
    if "image_url" in df.columns:
        df["Images"] = df["image_url"]
        df.drop(columns=["image_url"], inplace=True)

    # Fill blanks
    df = df.fillna("")

    # Create ID if not present
    if "id" not in df.columns:
        df["id"] = range(1, len(df) + 1)

    return df


data = load_data()

# -------------------- TEXT PREPROCESSING -------------------- #
nltk.download('punkt_tab', quiet=True)
stemmer = SnowballStemmer("english")

def preprocess(text):
    if not isinstance(text, str):
        return ""
    tokens = nltk.word_tokenize(text.lower())
    stemmed = [stemmer.stem(token) for token in tokens]
    return " ".join(stemmed)


# Preprocess Title + Description + Category
data["processed"] = (
    data["Title"] + " " +
    data["Description"] + " " +
    data["Category"]
).apply(preprocess)


# -------------------- TF-IDF MODEL -------------------- #
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(data["processed"])


# -------------------- SEARCH FUNCTION -------------------- #
def search_products(query):
    df = data.copy()

    query_processed = preprocess(query)
    query_vec = vectorizer.transform([query_processed])

    df["similarity"] = cosine_similarity(query_vec, tfidf_matrix)[0]

    results = df.sort_values(by="similarity", ascending=False).head(10)[
        ["id", "Title", "Description", "Category", "Images", "similarity"]
    ]
    return results


# -------------------- STREAMLIT UI -------------------- #
st.title("Search Engine and Product Recommendation System")

# Display logo
try:
    img = Image.open('logo.jpg')
    st.image(img, width=400, use_container_width=False)
except:
    st.warning("Logo not found. Please add logo.jpg to your project folder.")

query = st.text_input("Enter Product Name")
submit = st.button('Search')

if submit and query:
    results = search_products(query)

    st.write("### 🔎 Top Recommendations")

    for index, row in results.iterrows():
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader(row["Title"])
            st.write(f"**Category:** {row['Category']}")
            st.write(row["Description"])

        with col2:
            if row["Images"]:
                try:
                    st.image(row["Images"], use_container_width=True)
                except:
                    st.write("⚠️ Image not available")
            else:
                st.write("No image")

else:
    st.info("Type something above to start searching…")
