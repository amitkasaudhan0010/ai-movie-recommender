# 🎬 AI Movie Recommendation System

An AI-powered movie recommendation application built using Python, Machine Learning, and Streamlit.

🔗 **[View Live App](https://ai-movie-recommender-001.streamlit.app/)**

## 🚀 Project Overview

This application recommends movies similar to a user's selected movie using content-based filtering.

It uses TF-IDF Vectorization and Cosine Similarity to compare movie titles and genres.

## ✨ Features

- Search and select movies.
- Get five similar movie recommendations.
- Content-based recommendation algorithm.
- Interactive Streamlit interface.
- Similarity scores for recommendations.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Streamlit
- Pytest

## 📁 Project Structure

```text
ai-movie-recommender/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   └── recommender.py
├── data/
│   └── movies.csv
├── models/
└── tests/
    └── test_recommender.py
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/amitkasaudhan0010/ai-movie-recommender.git
cd ai-movie-recommender
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
python -m streamlit run app.py
```

## 🧪 Run Tests

```bash
python -m pytest -v
```

## 🧠 How It Works

1. Load movie information from the MovieLens dataset.
2. Clean movie titles and genres.
3. Convert movie features into numerical vectors using TF-IDF.
4. Calculate similarity using Cosine Similarity.
5. Recommend the five most similar movies.

## 📊 Dataset

MovieLens Small Dataset by GroupLens Research:

https://grouplens.org/datasets/movielens/latest/

## ⚠️ Limitations

- Recommendations are based on movie titles and genres.
- The system does not yet learn individual user preferences.
- Similarity scores are not ratings or guarantees of movie quality.

## 👨‍💻 Author

Developed as an AI Engineering portfolio project.

## 📜 License

This project is intended for educational and portfolio purposes.