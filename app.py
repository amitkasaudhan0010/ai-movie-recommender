import streamlit as st
import pandas as pd

from src.recommender import (
    build_recommendation_model,
    recommend_movies,
    get_movie_poster
)

# Website configuration
st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# Website heading


with st.sidebar:

    st.title("🎬 Movie AI")

    st.write("Your personal movie discovery platform.")

    st.divider()

    st.subheader("About this project")

    st.write(
        "This application uses Machine Learning "
        "to recommend movies similar to your favourite films."
    )

    st.subheader("Technologies")

    st.write(
        "- Python\n"
        "- Pandas\n"
        "- Scikit-learn\n"
        "- TF-IDF\n"
        "- Cosine Similarity\n"
        "- Streamlit\n"
        "- TMDB API"
    )

    st.divider()

    st.caption("Built as an AI Engineering Portfolio Project.")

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
    movies, similarity_matrix = build_recommendation_model(
        "data/movies.csv"
    )
    return movies, similarity_matrix


movies, similarity_matrix = load_model()

# Movie selection

# Movie search
movie_list = sorted(movies["title"].unique())

search_query = st.text_input(
    "🔍 Search for your favourite movie:",
    placeholder="Example: Toy Story"
)

# Filter movies based on search
if search_query:

    filtered_movies = [
        movie for movie in movie_list
        if search_query.lower() in movie.lower()
    ]

else:

    filtered_movies = movie_list

# Display matching movies
if filtered_movies:

    selected_movie = st.selectbox(
        "Choose a movie:",
        filtered_movies
    )

else:

    selected_movie = None

    st.warning("No matching movies found. Try another title.")


# Recommendation button
if st.button("Recommend Movies"):

    if selected_movie is None:

        st.warning("Please search and select a movie first.")

    else:

        recommendations = recommend_movies(
            selected_movie,
            movies,
            similarity_matrix,
            top_n=5
        )

        st.subheader("🍿 Recommended Movies")

        if recommendations.empty:
            st.warning("No recommendations found.")
        else:
            for _, movie in recommendations.iterrows():
                col1, col2 = st.columns([1, 3])

                # Get movie poster
                poster_url = get_movie_poster(movie["title"])

                with col1:
                    if poster_url:
                        st.image(poster_url, width=160)
                    else:
                        st.markdown(
                            """
                            <div style="display: flex; align-items: center; justify-content: center; height: 230px; background-color: #f0f2f6; border-radius: 8px; color: #666; text-align: center; padding: 10px;">
                                <div>
                                    <p style="font-size: 32px; margin: 0;">🎬</p>
                                    <p style="font-size: 14px; margin: 5px 0 0 0;">Poster unavailable</p>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                with col2:
                    st.markdown(f"### {movie['title']}")
                    st.write(f"Genres: {movie['genres']}")
                    st.progress(float(movie["similarity_score"]))
                    st.caption(f"Similarity: {movie['similarity_score']:.2%}")

                st.divider()

            st.caption(
                "Movie posters and metadata provided by TMDB. "
                "This product uses the TMDB API but is not endorsed or certified by TMDB."
            )
