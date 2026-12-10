
import pandas as pd
import requests
import re
import streamlit as st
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


def get_movie_poster(movie_title):

    try:
        token = st.secrets.get("TMDB_TOKEN")
    except Exception:
        token = None

    if not token:
        return None

    # Clean movie title (remove year like " (1995)") for better TMDB search results
    clean_title = re.sub(r'\s*\(\d{4}\)', '', movie_title).strip()

    url = "https://api.themoviedb.org/3/search/movie"

    headers = {
        "Authorization": f"Bearer {token}",
        "accept": "application/json"
    }

    params = {
        "query": clean_title
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        if results and results[0].get("poster_path"):

            poster_path = results[0]["poster_path"]

            poster_url = (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

            print(f"Poster URL for '{movie_title}': {poster_url}")

            return poster_url
        else:
            print(f"Poster unavailable for '{movie_title}' (No poster path found)")

    except (requests.RequestException, ValueError) as e:
        print(f"Error fetching poster for '{movie_title}': {e}")
        return None

    return None
