
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import (
    load_movies,
    clean_movies,
    prepare_movie_features
)


def build_recommendation_model(file_path):

    # Load movie dataset
    movies = load_movies(file_path)

    # Clean movie data
    movies = clean_movies(movies)

    # Prepare movie features
    movies = prepare_movie_features(movies)

    # Convert movie text into numerical vectors
    tfidf = TfidfVectorizer(stop_words="english")

    tfidf_matrix = tfidf.fit_transform(movies["features"])

    # Calculate similarity between movies
    similarity_matrix = cosine_similarity(tfidf_matrix)

    return movies, similarity_matrix


def recommend_movies(movie_title, movies, similarity_matrix, top_n=5):

    # Find selected movie
    matching_movies = movies[
        movies["title"].str.lower() == movie_title.lower()
    ]

    if matching_movies.empty:
        return pd.DataFrame()

    # Get selected movie index
    movie_index = matching_movies.index[0]

    # Get similarity scores
    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    # Sort movies by similarity
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Exclude the selected movie itself
    similarity_scores = [
        score for score in similarity_scores
        if score[0] != movie_index
    ]

    # Select top similar movies
    top_movies = similarity_scores[:top_n]

    # Get movie information
    movie_indices = [item[0] for item in top_movies]

    recommendations = movies.iloc[movie_indices].copy()

    recommendations["similarity_score"] = [
        item[1] for item in top_movies
    ]

    return recommendations
