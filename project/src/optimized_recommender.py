import numpy as np
import pandas as pd

from project.config import (
    TOP_K,
    MIN_RATING,
    MAX_RATING
)

from project.src.recommender import MovieRecommender


class OptimizedRecommender(MovieRecommender):
    """Confidence-weighted movie recommendation engine."""

    def __init__(self):

        super().__init__()

        # Training-only movie statistics
        self.movie_counts = np.asarray(
            self.interactions.sum(axis=0)
        ).ravel()

        self.movie_sums = np.asarray(
            self.matrix.sum(axis=0)
        ).ravel()

        self.global_mean = float(
            self.matrix.data.mean()
        )

        # Bayesian movie rating adjustment
        self.prior_strength = 10

        self.movie_priors = (
            self.movie_sums
            + self.prior_strength * self.global_mean
        ) / (
            self.movie_counts
            + self.prior_strength
        )

        # Minimum evidence requirements
        self.minimum_movie_ratings = 10
        self.minimum_support = 3
        self.confidence_strength = 5

    def calculate_evidence(self, user_id, method="item"):

        if method not in ("item", "user"):
            raise ValueError("Invalid recommendation method.")

        if user_id not in self.user_mapping:
            return None, None, None

        user_index = self.user_mapping[user_id]

        if method == "item":

            ratings = self.matrix.getrow(user_index)

            interactions = self.interactions.getrow(
                user_index
            )

            numerator = (
                ratings @ self.item_similarity
            ).toarray().ravel()

            denominator = (
                interactions @ self.item_similarity
            ).toarray().ravel()

            binary_similarity = (
                self.item_similarity[ratings.indices]
                .copy()
            )

            binary_similarity.data[:] = 1.0

            support = np.asarray(
                binary_similarity.sum(axis=0)
            ).ravel()

        else:

            similarities = self.user_similarity.getrow(
                user_index
            )

            numerator = (
                similarities @ self.matrix
            ).toarray().ravel()

            denominator = (
                similarities @ self.interactions
            ).toarray().ravel()

            binary_similarity = similarities.copy()

            binary_similarity.data[:] = 1.0

            support = (
                binary_similarity @ self.interactions
            ).toarray().ravel()

        return numerator, denominator, support

    def predict_scores(self, user_id, method="item"):

        numerator, denominator, support = (
            self.calculate_evidence(user_id, method)
        )

        if numerator is None:

            return np.full(
                self.matrix.shape[1],
                np.nan
            )

        scores = np.full(
            self.matrix.shape[1],
            np.nan,
            dtype=np.float64
        )

        valid = denominator > 0

        # Original collaborative filtering prediction
        raw_scores = np.zeros(
            self.matrix.shape[1],
            dtype=np.float64
        )

        np.divide(
            numerator,
            denominator,
            out=raw_scores,
            where=valid
        )

        # Confidence based on similarity evidence
        confidence = denominator / (
            denominator + self.confidence_strength
        )

        # Combine personalized predictions with movie priors
        scores[valid] = (
            confidence[valid] * raw_scores[valid]
            + (1 - confidence[valid])
            * self.movie_priors[valid]
        )

        return np.clip(
            scores,
            MIN_RATING,
            MAX_RATING
        )

    def recommend(self, user_id, method="item", top_k=TOP_K):

        columns = [
            "movieId",
            "title",
            "genres",
            "predicted_rating",
            "rating_count",
            "support",
            "ranking_score"
        ]

        if top_k <= 0:
            raise ValueError("Top K must be positive.")

        if method not in ("item", "user"):
            raise ValueError("Invalid recommendation method.")

        if user_id not in self.user_mapping:
            return pd.DataFrame(columns=columns)

        user_index = self.user_mapping[user_id]

        scores = self.predict_scores(
            user_id,
            method
        )

        _, denominator, support = self.calculate_evidence(
            user_id,
            method
        )

        # Exclude previously rated movies
        rated_indices = self.matrix.getrow(
            user_index
        ).indices

        scores[rated_indices] = np.nan

        # Select candidates with sufficient evidence
        valid = (
            np.isfinite(scores)
            & (
                self.movie_counts
                >= self.minimum_movie_ratings
            )
            & (
                support
                >= self.minimum_support
            )
        )

        valid_indices = np.flatnonzero(valid)

        # Popularity confidence adjustment
        popularity_confidence = self.movie_counts / (
            self.movie_counts + self.prior_strength
        )

        ranking_scores = (
            scores
            * popularity_confidence
        )

        ranked_indices = valid_indices[
            np.argsort(
                -ranking_scores[valid_indices],
                kind="stable"
            )
        ][:top_k]

        recommendations = []

        for index in ranked_indices:

            recommendations.append({

                "movieId": self.reverse_movie_mapping[
                    int(index)
                ],

                "predicted_rating": float(
                    scores[index]
                ),

                "rating_count": int(
                    self.movie_counts[index]
                ),

                "support": int(
                    support[index]
                ),

                "ranking_score": float(
                    ranking_scores[index]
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
            "ranking_score",
            ascending=False,
            kind="stable"
        ).reset_index(drop=True)


def main():

    print("=" * 75)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("OPTIMIZED RECOMMENDATION ENGINE")
    print("=" * 75)

    engine = OptimizedRecommender()

    user_id = 1

    print("\nSelected User ID:", user_id)

    print("\n1. OPTIMIZATION PARAMETERS")

    print(
        "Global Training Rating:",
        round(engine.global_mean, 4)
    )

    print(
        "Minimum Movie Ratings:",
        engine.minimum_movie_ratings
    )

    print(
        "Minimum Supporting Interactions:",
        engine.minimum_support
    )

    print(
        "Confidence Strength:",
        engine.confidence_strength
    )

    print(
        "Bayesian Prior Strength:",
        engine.prior_strength
    )

    history = engine.get_user_history(user_id)

    for method in ["item", "user"]:

        print(
            f"\nOPTIMIZED {method.upper()}-BASED "
            "RECOMMENDATIONS"
        )

        recommendations = engine.recommend(
            user_id,
            method=method,
            top_k=10
        )

        print(
            recommendations.round(4).to_string(
                index=False
            )
        )

        assert not recommendations.empty

        assert recommendations["movieId"].is_unique

        assert len(recommendations) <= 10

        assert recommendations[
            "ranking_score"
        ].is_monotonic_decreasing

        assert recommendations[
            "predicted_rating"
        ].between(
            MIN_RATING,
            MAX_RATING
        ).all()

        assert (
            recommendations["rating_count"]
            >= engine.minimum_movie_ratings
        ).all()

        assert (
            recommendations["support"]
            >= engine.minimum_support
        ).all()

        assert not set(
            recommendations["movieId"]
        ).intersection(
            set(history["movieId"])
        )

        print("\nValidation: Passed")

    print("\nOptimized recommendation engine")
    print("completed successfully.")

    print("=" * 75)


if __name__ == "__main__":
    main()