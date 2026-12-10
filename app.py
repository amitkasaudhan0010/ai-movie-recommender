
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import (
    load_movies,
    clean_movies,
    prepare_movie_features
)


def build_recommendation_model(file_path):

    movies = load_movies(file_path)
    movies = clean_movies(movies)
    movies = prepare_movie_features(movies)

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["features"])

    return movies, tfidf_matrix


def recommend_movies(movie_title, movies, tfidf_matrix, top_n=5):

    matching_movies = movies[
        movies["title"].str.lower() == movie_title.lower()
    ]

    if matching_movies.empty:
        return pd.DataFrame()

    movie_index = matching_movies.index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[::-1]

    similar_indices = [
        index for index in similar_indices
        if index != movie_index
    ][:top_n]

    recommendations = movies.iloc[similar_indices].copy()

    recommendations["similarity_score"] = [
        similarity_scores[index]
        for index in similar_indices
    ]

    return recommendations


import streamlit as st

from src.recommender import (
    build_recommendation_model,
    recommend_movies
)

# Website configuration
st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# Website heading
st.title("🎬 AI Movie Recommendation System")
st.markdown(
    """
    ### Find your next favourite movie!

    Select a movie you enjoy and let our AI
    discover similar movies for you.

    **Powered by:** Python, TF-IDF and Cosine Similarity
    """
)

st.write(
    "Discover movies similar to your favourite films "
    "using Machine Learning."
)

# Load AI model
@st.cache_resource
def load_model():

    movies, tfidf_matrix = build_recommendation_model(
        "data/movies.csv"
    )

    return movies, tfidf_matrix


movies, tfidf_matrix = load_model()

# Movie selection
movie_list = sorted(movies["title"].unique())

selected_movie = st.selectbox(
    "Choose your favourite movie:",
    movie_list
)

# Recommendation button
if st.button("Recommend Movies"):

    recommendations = recommend_movies(
        selected_movie,
        movies,
        tfidf_matrix,
        top_n=5
    )

    st.subheader("🍿 Recommended Movies")

    if recommendations.empty:

        st.warning("No recommendations found.")

    else:

        for _, movie in recommendations.iterrows():

            st.markdown(f"### 🎥 {movie['title']}")

            st.write(f"Genres: {movie['genres']}")

            st.progress(
                float(movie["similarity_score"])
            )

            st.caption(
                f"Similarity: "
                f"{movie['similarity_score']:.2%}"
            )

            st.divider()
