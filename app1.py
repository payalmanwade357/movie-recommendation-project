import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Movie Recommendation System")

# Load Dataset
df = pd.read_csv(r"D:\payal\NLP\03_movie_recommendation\final_data.csv")

# -----------------------------
# Generate Similarities Button
# -----------------------------
if st.button("Generate similarities"):

    cv = CountVectorizer(max_features=5000, stop_words="english")
    movie_vectors = cv.fit_transform(df["tags"].fillna("")).toarray()

    similarities = cosine_similarity(movie_vectors)

    with open(r"D:\payal\NLP\03_movie_recommendation\similarities.pkl", "wb") as file:
        pickle.dump(similarities, file)

    st.success("✅ similarities.pkl generated successfully!")

# -----------------------------
# Load similarities.pkl
# -----------------------------
similarities = None

if os.path.exists(r"D:\payal\NLP\03_movie_recommendation\similarities.pkl"):
    with open(r"D:\payal\NLP\03_movie_recommendation\similarities.pkl", "rb") as file:
        similarities = pickle.load(file)

# Movie Names
names = sorted(df["title"].unique())


def get_movie_index(name):
    for i in df.index:
        if df.loc[i, "title"] == name:
            return i
    return -1


def get_movie_name(index):
    return df.loc[index, "title"]


name = st.selectbox("Select Movie You Watched", names)

# -----------------------------
# Recommend Button
# -----------------------------
if st.button("Recommend"):

    if similarities is None:
        st.error("❌ Please click 'Generate similarities' first.")

    else:
        index = get_movie_index(name)

        if index == -1:
            st.error("Movie not found")

        else:
            st.subheader("Recommended Movies")

            similarity_scores = list(enumerate(similarities[index]))
            similarity_scores = sorted(
                similarity_scores,
                key=lambda x: x[1],
                reverse=True
            )

            for i in range(1, 6):
                movie_index = similarity_scores[i][0]
                st.write(f"{i}. {get_movie_name(movie_index)}")