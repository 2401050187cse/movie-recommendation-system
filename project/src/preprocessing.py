from project.config import (
    PROCESSED_DATA_DIR,
    MIN_RATING,
    MAX_RATING
)

from project.src.data_loader import load_datasets


def clean_movies(movies):
    """Clean movie records."""

    movies = movies.copy()

    movies = movies.dropna(
        subset=["movieId", "title", "genres"]
    )

    movies = movies.drop_duplicates(
        subset=["movieId"]
    )

    movies["title"] = movies["title"].str.strip()

    movies = movies.reset_index(drop=True)

    return movies


def clean_ratings(ratings, movies):
    """Clean and validate rating records."""

    ratings = ratings.copy()

    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating", "timestamp"]
    )

    # Keep valid rating values
    ratings = ratings[
        ratings["rating"].between(
            MIN_RATING, MAX_RATING
        )
    ]

    # Keep the latest rating for each user-movie pair
    ratings = ratings.sort_values("timestamp")

    ratings = ratings.drop_duplicates(
        subset=["userId", "movieId"],
        keep="last"
    )

    # Remove ratings for unknown movies
    ratings = ratings[
        ratings["movieId"].isin(movies["movieId"])
    ]

    ratings = ratings.reset_index(drop=True)

    return ratings


def preprocess_data():
    """Load, clean and save datasets."""

    movies, ratings = load_datasets()

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("DATA PREPROCESSING")
    print("=" * 60)

    print("\nOriginal Dataset")
    print("Movies:", movies.shape)
    print("Ratings:", ratings.shape)

    movies = clean_movies(movies)
    ratings = clean_ratings(ratings, movies)

    print("\nCleaned Dataset")
    print("Movies:", movies.shape)
    print("Ratings:", ratings.shape)

    print("\nValidation")
    print("Movie missing values:", movies.isnull().sum().sum())
    print("Rating missing values:", ratings.isnull().sum().sum())
    print("Unique users:", ratings["userId"].nunique())
    print("Unique movies:", movies["movieId"].nunique())

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    movies.to_csv(
        PROCESSED_DATA_DIR / "cleaned_movies.csv",
        index=False
    )

    ratings.to_csv(
        PROCESSED_DATA_DIR / "cleaned_ratings.csv",
        index=False
    )

    print("\nProcessed datasets saved successfully.")
    print("Data preprocessing completed successfully.")
    print("=" * 60)

    return movies, ratings


if __name__ == "__main__":
    preprocess_data()