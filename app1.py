import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------
# Page Title
# ---------------------------------
st.set_page_config(page_title="Movie Recommendation System")
st.title("🎬 Movie Recommendation System")

# ---------------------------------
# Load Dataset
# ---------------------------------
df = pd.read_csv("final_data.csv")

# ---------------------------------
# Generate similarities.pkl (only once)
# ---------------------------------
if not os.path.exists("similarities.pkl"):

    with st.spinner("Generating movie similarities..."):

        cv = CountVectorizer(
            max_features=5000,
            stop_words="english"
        )

        movie_vectors = cv.fit_transform(
            df["tags"].fillna("")
        ).toarray()

        similarities = cosine_similarity(movie_vectors)

        with open("similarities.pkl", "wb") as file:
            pickle.dump(similarities, file)

    st.success("✅ similarities.pkl generated successfully!")

# ---------------------------------
# Load similarities.pkl
# ---------------------------------
with open("similarities.pkl", "rb") as file:
    similarities = pickle.load(file)

# ---------------------------------
# Movie List
# ---------------------------------
names = sorted(df["title"].unique())

# ---------------------------------
# Functions
# ---------------------------------
def get_movie_index(movie_name):
    result = df[df["title"] == movie_name]

    if result.empty:
        return -1

    return result.index[0]


def recommend(movie_name):

    index = get_movie_index(movie_name)

    if index == -1:
        return []

    similarity_scores = list(enumerate(similarities[index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for movie in similarity_scores[1:6]:
        movie_index = movie[0]
        recommendations.append(df.iloc[movie_index]["title"])

    return recommendations

# ---------------------------------
# UI
# ---------------------------------
selected_movie = st.selectbox(
    "Select Movie You Watched",
    names
)

if st.button("Recommend"):

    movies = recommend(selected_movie)

    if len(movies) == 0:
        st.error("Movie not found.")

    else:
        st.subheader("🎥 Recommended Movies")

        for i, movie in enumerate(movies, start=1):
            st.write(f"{i}. {movie}")
