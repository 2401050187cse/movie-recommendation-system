import pandas as pd

from project.config import MODELS_DIR, PROCESSED_DATA_DIR


class EvaluationService:

    def get_evaluation_results(self):

        results = pd.read_csv(
            MODELS_DIR / "optimized_evaluation_results.csv"
        )

        return results.to_dict(orient="records")

    def get_model_comparison(self):

        comparison = pd.read_csv(
            MODELS_DIR / "model_comparison.csv"
        )

        return comparison.to_dict(orient="records")

    def get_system_information(self):

        movies = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_movies.csv"
        )

        ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_ratings.csv"
        )

        train = pd.read_csv(
            PROCESSED_DATA_DIR / "train_ratings.csv"
        )

        test = pd.read_csv(
            PROCESSED_DATA_DIR / "test_ratings.csv"
        )

        return {
            "dataset": "MovieLens Latest Small",
            "total_movies": len(movies),
            "total_users": int(ratings["userId"].nunique()),
            "total_ratings": len(ratings),
            "training_ratings": len(train),
            "testing_ratings": len(test),
            "average_rating": round(
                float(ratings["rating"].mean()), 4
            ),
            "training_percentage": round(
                len(train) / len(ratings) * 100, 2
            ),
            "testing_percentage": round(
                len(test) / len(ratings) * 100, 2
            ),
            "recommendation_methods": [
                "Item-Based Collaborative Filtering",
                "User-Based Collaborative Filtering",
                "Cosine Similarity",
                "Popularity-Based Recommendations",
            ],
            "model_type": "Optimized Collaborative Filtering",
        }