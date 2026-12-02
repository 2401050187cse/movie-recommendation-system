import json
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from project.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TOP_K,
    MIN_RATING,
    MAX_RATING
)


class MovieRecommender:
    """Personalized movie recommendation engine."""

    def __init__(self):

        self.movies = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_movies.csv"
        )

        self.matrix = load_npz(
            PROCESSED_DATA_DIR / "user_item_matrix.npz"
        ).tocsr()

        self.item_similarity = load_npz(
            MODELS_DIR / "item_similarity.npz"
        ).tocsr()

        self.user_similarity = load_npz(
            MODELS_DIR / "user_similarity.npz"
        ).tocsr()

        self.user_mapping = self.load_mapping(
            "user_mapping.json"
        )

        self.movie_mapping = self.load_mapping(
            "movie_mapping.json"
        )

        self.reverse_movie_mapping = {
            index: movie_id
            for movie_id, index
            in self.movie_mapping.items()
        }

        # Validate model dimensions
        assert self.matrix.shape == (
            len(self.user_mapping),
            len(self.movie_mapping)
        )

        assert self.item_similarity.shape == (
            self.matrix.shape[1],
            self.matrix.shape[1]
        )

        assert self.user_similarity.shape == (
            self.matrix.shape[0],
            self.matrix.shape[0]
        )

        # Binary interaction matrix
        self.interactions = self.matrix.copy()
        self.interactions.data[:] = 1.0

    @staticmethod
    def load_mapping(filename):

        with open(
            PROCESSED_DATA_DIR / filename,
            "r"
        ) as file:

            return {
                int(key): value
                for key, value
                in json.load(file).items()
            }

    def get_user_history(self, user_id):

        if user_id not in self.user_mapping:
            return pd.DataFrame(
                columns=["movieId", "title", "genres", "rating"]
            )

        user_index = self.user_mapping[user_id]

        user_row = self.matrix.getrow(user_index)

        history = pd.DataFrame({
            "movieId": [
                self.reverse_movie_mapping[index]
                for index in user_row.indices
            ],
            "rating": user_row.data
        })

        return history.merge(
            self.movies,
            on="movieId",
            how="inner"
        ).sort_values(
            "rating",
            ascending=False
        )

    def predict_scores(self, user_id, method="item"):

        """Predict ratings using collaborative filtering."""

        if method not in ("item", "user"):
            raise ValueError(
                "Method must be 'item' or 'user'."
            )

        if user_id not in self.user_mapping:
            return np.full(self.matrix.shape[1], np.nan)

        user_index = self.user_mapping[user_id]

        if method == "item":

            user_ratings = self.matrix.getrow(
                user_index
            )

            user_interactions = self.interactions.getrow(
                user_index
            )

            numerator = (
                user_ratings @ self.item_similarity
            ).toarray().ravel()

            denominator = (
                user_interactions @ self.item_similarity
            ).toarray().ravel()

        else:

            similar_users = self.user_similarity.getrow(
                user_index
            )

            numerator = (
                similar_users @ self.matrix
            ).toarray().ravel()

            denominator = (
                similar_users @ self.interactions
            ).toarray().ravel()

        scores = np.full(
            self.matrix.shape[1],
            np.nan,
            dtype=np.float64
        )

        np.divide(
            numerator,
            denominator,
            out=scores,
            where=denominator > 0
        )

        return np.clip(
            scores,
            MIN_RATING,
            MAX_RATING
        )

    def recommend(self, user_id, method="item", top_k=TOP_K):

        """Generate ranked personalized recommendations."""

        columns = [
            "movieId",
            "title",
            "genres",
            "predicted_rating"
        ]

        if top_k <= 0:
            raise ValueError("Top K must be positive.")

        if user_id not in self.user_mapping:
            return pd.DataFrame(columns=columns)

        user_index = self.user_mapping[user_id]

        scores = self.predict_scores(
            user_id,
            method
        )

        # Exclude previously rated training movies
        rated_indices = self.matrix.getrow(
            user_index
        ).indices

        scores[rated_indices] = np.nan

        # Select valid predictions
        valid_indices = np.flatnonzero(
            np.isfinite(scores)
        )

        # Rank by predicted rating
        ranked_indices = valid_indices[
            np.argsort(
                -scores[valid_indices],
                kind="stable"
            )
        ][:top_k]

        recommendations = []

        for movie_index in ranked_indices:

            recommendations.append({
                "movieId": self.reverse_movie_mapping[
                    int(movie_index)
                ],
                "predicted_rating": float(
                    scores[movie_index]
                )
            })

        if not recommendations:
            return pd.DataFrame(columns=columns)

        results = pd.DataFrame(recommendations)

        results = results.merge(
            self.movies,
            on="movieId",
            how="inner"
        )

        return results[columns].sort_values(
            "predicted_rating",
            ascending=False,
            kind="stable"
        ).reset_index(drop=True)


def validate_recommendations(
    recommendations,
    history,
    top_k
):

    assert not recommendations.empty

    assert recommendations["movieId"].is_unique

    assert len(recommendations) <= top_k

    assert recommendations[
        "predicted_rating"
    ].between(
        MIN_RATING,
        MAX_RATING
    ).all()

    assert recommendations[
        "predicted_rating"
    ].is_monotonic_decreasing

    assert not set(
        recommendations["movieId"]
    ).intersection(
        set(history["movieId"])
    )


def main():

    print("=" * 75)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("PERSONALIZED RECOMMENDATION ENGINE")
    print("=" * 75)

    engine = MovieRecommender()

    user_id = 1

    print("\nSelected User ID:", user_id)

    history = engine.get_user_history(user_id)

    print("\n1. USER RATING HISTORY")
    print("Previously Rated Movies:", len(history))

    print(
        history.head(10).to_string(index=False)
    )

    print("\n2. ITEM-BASED RECOMMENDATIONS")

    item_recommendations = engine.recommend(
        user_id,
        method="item",
        top_k=10
    )

    print(
        item_recommendations.round(4).to_string(
            index=False
        )
    )

    print("\n3. USER-BASED RECOMMENDATIONS")

    user_recommendations = engine.recommend(
        user_id,
        method="user",
        top_k=10
    )

    print(
        user_recommendations.round(4).to_string(
            index=False
        )
    )

    validate_recommendations(
        item_recommendations,
        history,
        10
    )

    validate_recommendations(
        user_recommendations,
        history,
        10
    )

    print("\n4. VALIDATION")

    print("Item-based recommendations: Passed")
    print("User-based recommendations: Passed")
    print("Previously rated movies excluded: Passed")
    print("Predicted rating range: Passed")
    print("Descending ranking: Passed")
    print("Duplicate recommendations excluded: Passed")
    print("Top K recommendation limit: Passed")

    print("\nPersonalized recommendation engine")
    print("completed successfully.")

    print("=" * 75)


if __name__ == "__main__":
    main()