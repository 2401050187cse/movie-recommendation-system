import pandas as pd
from project.config import MOVIES_FILE, RATINGS_FILE


def load_movies():
    """Load the movies dataset."""

    if not MOVIES_FILE.exists():
        raise FileNotFoundError(
            f"Movies dataset not found: {MOVIES_FILE}"
        )

    return pd.read_csv(MOVIES_FILE)


def load_ratings():
    """Load the ratings dataset."""

    if not RATINGS_FILE.exists():
        raise FileNotFoundError(
            f"Ratings dataset not found: {RATINGS_FILE}"
        )

    return pd.read_csv(RATINGS_FILE)


def load_datasets():
    """Load movies and ratings datasets."""

    movies = load_movies()
    ratings = load_ratings()

    return movies, ratings