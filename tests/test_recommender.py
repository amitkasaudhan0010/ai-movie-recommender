
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.recommender import recommend_movies


def test_recommend_movies():

    movies = pd.DataFrame({
        "title": [
            "Toy Story (1995)",
            "Jumanji (1995)",
            "Grumpier Old Men (1995)"
        ],
        "genres": [
            "Adventure Animation Children",
            "Adventure Children Fantasy",
            "Comedy Romance"
        ],
        "features": [
            "Toy Story Adventure Animation Children",
            "Jumanji Adventure Children Fantasy",
            "Grumpier Old Men Comedy Romance"
        ]
    })

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(movies["features"])
    similarity_matrix = cosine_similarity(tfidf_matrix)

    recommendations = recommend_movies(
        "Toy Story (1995)",
        movies,
        similarity_matrix,
        top_n=2
    )

    assert len(recommendations) == 2
    assert "Toy Story (1995)" not in recommendations["title"].values
    assert recommendations.iloc[0]["title"] == "Jumanji (1995)"


def test_unknown_movie():

    movies = pd.DataFrame({
        "title": ["Toy Story (1995)"],
        "genres": ["Animation"],
        "features": ["Toy Story Animation"]
    })

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(movies["features"])

    recommendations = recommend_movies(
        "Unknown Movie",
        movies,
        tfidf_matrix
    )

    assert recommendations.empty
