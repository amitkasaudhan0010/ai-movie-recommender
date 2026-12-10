
import pandas as pd


def load_movies(file_path):
    """
    Load movie data from a CSV file.
    """

    movies = pd.read_csv(file_path)

    return movies


def clean_movies(movies):
    """
    Clean movie data before giving it to the AI.
    """

    # Remove rows without movie titles
    movies = movies.dropna(subset=["title"])

    # Replace missing genres
    movies["genres"] = movies["genres"].fillna("")

    # Remove duplicate movie IDs
    movies = movies.drop_duplicates(subset=["movieId"])

    # Create a clean genre text column
    movies["genres"] = movies["genres"].str.replace(
        "|", " ", regex=False
    )

    return movies.reset_index(drop=True)


def prepare_movie_features(movies):
    """
    Combine movie title and genres into one feature.
    """

    movies["features"] = (
        movies["title"].fillna("")
        + " "
        + movies["genres"].fillna("").str.replace("|", " ", regex=False)
    )

    return movies
