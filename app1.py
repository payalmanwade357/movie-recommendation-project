import streamlit as st
import pandas as pd
import pickle

st.title("Movie Recommendation System")


df = pd.read_csv("D:\\payal\\NLP\\03_movie_recommendation\\final_data.csv")

similarities = pickle.load(open("D:\\payal\\NLP\\03_movie_recommendation\\similarities.pkl", "rb"))

names = sorted(df['title'].unique())

def get_movie_index(name):
    for i in df.index:
        if df.loc[i, 'title'] == name:
            return i
    else:
        return -1
    
def get_movie_name(index):
    if index > len(df):
        return ""
    else:
        return df.loc[index, 'title']      

name = st.selectbox("Select Movie You Watched",names)
if st.button("Recommend"):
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