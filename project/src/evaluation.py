import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

from project.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TOP_K,
    RELEVANCE_THRESHOLD
)

from project.src.recommender import MovieRecommender


class ModelEvaluator:
    """Evaluate movie recommendation models."""

    def __init__(self):

        self.engine = MovieRecommender()

        self.train_ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "train_ratings.csv"
        )

        self.test_ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "test_ratings.csv"
        )

        self.total_movies = len(
            self.engine.movie_mapping
        )

    def validate_data_leakage(self):

        """Check overlapping train-test interactions."""

        overlap = self.train_ratings.merge(
            self.test_ratings,
            on=["userId", "movieId"]
        )

        assert overlap.empty, "Data leakage detected!"

        assert self.engine.matrix.nnz == len(
            self.train_ratings
        )

        # Verify every training rating in the matrix
        for row in self.train_ratings.itertuples(index=False):

            user_index = self.engine.user_mapping[
                row.userId
            ]

            movie_index = self.engine.movie_mapping[
                row.movieId
            ]

            matrix_rating = self.engine.matrix[
                user_index,
                movie_index
            ]

            assert np.isclose(
                matrix_rating,
                row.rating
            )

        # Verify test ratings are absent from training matrix
        for row in self.test_ratings.itertuples(index=False):

            user_index = self.engine.user_mapping[
                row.userId
            ]

            movie_index = self.engine.movie_mapping[
                row.movieId
            ]

            assert self.engine.matrix[
                user_index,
                movie_index
            ] == 0

        print("Overlapping interactions:", len(overlap))
        print("Training matrix validation: Passed")
        print("Held-out interaction validation: Passed")

        return True

    def evaluate(self, method="item", top_k=TOP_K):

        """Evaluate a collaborative filtering model."""

        actual_ratings = []
        predicted_ratings = []

        precision_scores = []
        recall_scores = []

        recommended_movies = set()

        total_test_ratings = len(self.test_ratings)

        evaluated_users = 0

        for user_id, user_test in self.test_ratings.groupby(
            "userId"
        ):

            if user_id not in self.engine.user_mapping:
                continue

            # Generate rating predictions
            scores = self.engine.predict_scores(
                user_id,
                method=method
            )

            # Evaluate rating prediction accuracy
            for row in user_test.itertuples(index=False):

                movie_index = self.engine.movie_mapping.get(
                    row.movieId
                )

                if movie_index is None:
                    continue

                predicted_rating = scores[movie_index]

                if np.isfinite(predicted_rating):

                    actual_ratings.append(
                        float(row.rating)
                    )

                    predicted_ratings.append(
                        float(predicted_rating)
                    )

            # Generate Top K recommendations
            recommendations = self.engine.recommend(
                user_id,
                method=method,
                top_k=top_k
            )

            recommended_ids = set(
                recommendations["movieId"]
            )

            recommended_movies.update(
                recommended_ids
            )

            # Relevant movies from unseen test ratings
            relevant_movies = set(
                user_test.loc[
                    user_test["rating"]
                    >= RELEVANCE_THRESHOLD,
                    "movieId"
                ]
            )

            # Evaluate ranking for users with relevant movies
            if relevant_movies:

                hits = len(
                    recommended_ids.intersection(
                        relevant_movies
                    )
                )

                precision = hits / top_k

                recall = hits / len(
                    relevant_movies
                )

                precision_scores.append(precision)

                recall_scores.append(recall)

                evaluated_users += 1

        # Rating prediction metrics
        if actual_ratings:

            rmse = np.sqrt(
                mean_squared_error(
                    actual_ratings,
                    predicted_ratings
                )
            )

            mae = mean_absolute_error(
                actual_ratings,
                predicted_ratings
            )

        else:

            rmse = np.nan
            mae = np.nan

        # Ranking metrics
        precision_at_k = (
            np.mean(precision_scores)
            if precision_scores
            else np.nan
        )

        recall_at_k = (
            np.mean(recall_scores)
            if recall_scores
            else np.nan
        )

        # Catalog recommendation coverage
        recommendation_coverage = (
            len(recommended_movies)
            / self.total_movies
        ) * 100

        # Rating prediction coverage
        prediction_coverage = (
            len(predicted_ratings)
            / total_test_ratings
        ) * 100

        results = {
            "model": method,
            "top_k": top_k,
            "precision_at_k": precision_at_k,
            "recall_at_k": recall_at_k,
            "rmse": rmse,
            "mae": mae,
            "recommendation_coverage":
                recommendation_coverage,
            "prediction_coverage":
                prediction_coverage,
            "evaluated_users": evaluated_users,
            "predicted_ratings": len(predicted_ratings),
            "total_test_ratings": total_test_ratings,
            "unique_recommended_movies":
                len(recommended_movies)
        }

        return results


def print_results(results):

    print("\nModel:", results["model"].upper())

    print("-" * 60)

    print(
        f"Precision@{results['top_k']}:",
        round(results["precision_at_k"], 4)
    )

    print(
        f"Recall@{results['top_k']}:",
        round(results["recall_at_k"], 4)
    )

    print("RMSE:", round(results["rmse"], 4))

    print("MAE:", round(results["mae"], 4))

    print(
        "Recommendation Coverage:",
        round(results["recommendation_coverage"], 2),
        "%"
    )

    print(
        "Prediction Coverage:",
        round(results["prediction_coverage"], 2),
        "%"
    )

    print(
        "Evaluated Ranking Users:",
        results["evaluated_users"]
    )

    print(
        "Predicted Ratings:",
        results["predicted_ratings"]
    )

    print(
        "Total Test Ratings:",
        results["total_test_ratings"]
    )

    print(
        "Unique Recommended Movies:",
        results["unique_recommended_movies"]
    )


def main():

    print("=" * 75)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("MODEL EVALUATION")
    print("=" * 75)

    evaluator = ModelEvaluator()

    print("\n1. DATASET INFORMATION")

    print(
        "Training Ratings:",
        len(evaluator.train_ratings)
    )

    print(
        "Testing Ratings:",
        len(evaluator.test_ratings)
    )

    print("Total Movies:", evaluator.total_movies)

    print("Top K:", TOP_K)

    print(
        "Relevance Threshold:",
        RELEVANCE_THRESHOLD
    )

    print("\n2. DATA LEAKAGE VALIDATION")

    evaluator.validate_data_leakage()

    print("\n3. ITEM-BASED MODEL EVALUATION")

    item_results = evaluator.evaluate(
        method="item",
        top_k=TOP_K
    )

    print_results(item_results)

    print("\n4. USER-BASED MODEL EVALUATION")

    user_results = evaluator.evaluate(
        method="user",
        top_k=TOP_K
    )

    print_results(user_results)

    results = pd.DataFrame([
        item_results,
        user_results
    ])

    print("\n5. MODEL COMPARISON")

    comparison_columns = [
        "model",
        "precision_at_k",
        "recall_at_k",
        "rmse",
        "mae",
        "recommendation_coverage",
        "prediction_coverage"
    ]

    print(
        results[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        MODELS_DIR / "evaluation_results.csv",
        index=False
    )

    print("\nEvaluation results saved successfully.")
    print("Model evaluation completed successfully.")

    print("=" * 75)


if __name__ == "__main__":
    main()