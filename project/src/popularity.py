import pandas as pd

from project.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TOP_K,
    MIN_RATINGS
)


class PopularityRecommender:
    """Popularity-based movie recommendation engine."""

    def __init__(self):

        self.movies = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_movies.csv"
        )

        self.ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "train_ratings.csv"
        )

        self.popular_movies = self.build_popularity_model()

    def build_popularity_model(self):

        """Calculate weighted movie popularity scores."""

        movie_stats = (
            self.ratings.groupby("movieId")["rating"]
            .agg(["mean", "count"])
            .reset_index()
        )

        movie_stats = movie_stats.rename(
            columns={
                "mean": "average_rating",
                "count": "rating_count"
            }
        )

        global_average = self.ratings["rating"].mean()

        minimum_ratings = MIN_RATINGS

        R = movie_stats["average_rating"]
        v = movie_stats["rating_count"]
        m = minimum_ratings
        C = global_average

        movie_stats["weighted_rating"] = (
            (v / (v + m)) * R
            + (m / (v + m)) * C
        )

        # Remove movies with insufficient ratings
        movie_stats = movie_stats[
            movie_stats["rating_count"] >= minimum_ratings
        ]

        popular_movies = movie_stats.merge(
            self.movies,
            on="movieId",
            how="inner"
        )

        popular_movies = popular_movies.sort_values(
            ["weighted_rating", "rating_count", "movieId"],
            ascending=[False, False, True]
        ).reset_index(drop=True)

        return popular_movies

    def recommend(self, top_k=TOP_K, exclude_movies=None):

        """Return top popular movies."""

        if top_k <= 0:
            raise ValueError("Top K must be positive.")

        results = self.popular_movies.copy()

        if exclude_movies is not None:

            results = results[
                ~results["movieId"].isin(exclude_movies)
            ]

        columns = [
            "movieId",
            "title",
            "genres",
            "average_rating",
            "rating_count",
            "weighted_rating"
        ]

        return results[columns].head(
            top_k
        ).reset_index(drop=True)

    def save_model(self):

        MODELS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.popular_movies.to_csv(
            MODELS_DIR / "popular_movies.csv",
            index=False
        )


class ColdStartRecommender:
    """Handle new users and insufficient recommendations."""

    def __init__(self):

        from project.src.recommender import MovieRecommender

        self.personalized_engine = MovieRecommender()

        self.popularity_engine = PopularityRecommender()

    def recommend(self, user_id, method="item", top_k=TOP_K):

        if top_k <= 0:
            raise ValueError("Top K must be positive.")

        if method not in ("item", "user"):
            raise ValueError("Invalid recommendation method.")

        history = self.personalized_engine.get_user_history(
            user_id
        )

        rated_movies = set(history["movieId"])

        recommendations = self.personalized_engine.recommend(
            user_id,
            method=method,
            top_k=top_k
        )

        recommendations = recommendations.rename(
            columns={"predicted_rating": "score"}
        )

        recommendations["recommendation_type"] = method

        remaining = top_k - len(recommendations)

        if remaining > 0:

            excluded_movies = rated_movies.union(
                set(recommendations["movieId"])
            )

            fallback = self.popularity_engine.recommend(
                top_k=remaining,
                exclude_movies=excluded_movies
            )

            fallback = fallback.rename(
                columns={"weighted_rating": "score"}
            )

            fallback["recommendation_type"] = "popularity"

            columns = [
                "movieId",
                "title",
                "genres",
                "score",
                "recommendation_type"
            ]

            recommendations = pd.concat(
                [
                    recommendations[columns],
                    fallback[columns]
                ],
                ignore_index=True
            )

        return recommendations.reset_index(drop=True)

    def recommend_for_movie(self, movie_id, top_k=TOP_K):

        """Return similar movies or popular alternatives."""

        from project.src.similarity import MovieSimilarity

        if top_k <= 0:
            raise ValueError("Top K must be positive.")

        similarity_engine = MovieSimilarity()

        similar_movies = similarity_engine.get_similar_movies(
            movie_id,
            top_k=top_k
        )

        if not similar_movies.empty:

            similar_movies["recommendation_type"] = "similarity"

            return similar_movies

        fallback = self.popularity_engine.recommend(
            top_k=top_k,
            exclude_movies=[movie_id]
        )

        fallback["recommendation_type"] = "popularity"

        return fallback


def main():

    print("=" * 75)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("COLD-START AND POPULARITY ENGINE")
    print("=" * 75)

    engine = ColdStartRecommender()

    engine.popularity_engine.save_model()

    print("\n1. TOP 10 POPULAR MOVIES")

    popular_movies = engine.popularity_engine.recommend(
        top_k=10
    )

    print(
        popular_movies.round(4).to_string(index=False)
    )

    print("\n2. EXISTING USER RECOMMENDATIONS")

    existing_user = 1

    existing_recommendations = engine.recommend(
        existing_user,
        method="item",
        top_k=10
    )

    print("User ID:", existing_user)

    print(
        existing_recommendations.round(4).to_string(
            index=False
        )
    )

    print("\n3. NEW USER RECOMMENDATIONS")

    new_user = 9999

    new_user_recommendations = engine.recommend(
        new_user,
        top_k=10
    )

    print("New User ID:", new_user)

    print(
        new_user_recommendations.round(4).to_string(
            index=False
        )
    )

    print("\n4. NEW MOVIE FALLBACK")

    new_movie = 999999

    new_movie_recommendations = engine.recommend_for_movie(
        new_movie,
        top_k=10
    )

    print("New Movie ID:", new_movie)

    print(
        new_movie_recommendations.round(4).to_string(
            index=False
        )
    )

    # Validation

    assert len(popular_movies) == 10

    assert len(existing_recommendations) == 10

    assert len(new_user_recommendations) == 10

    assert len(new_movie_recommendations) == 10

    assert (
        new_user_recommendations["recommendation_type"]
        == "popularity"
    ).all()

    assert (
        new_movie_recommendations["recommendation_type"]
        == "popularity"
    ).all()

    assert new_user_recommendations["movieId"].is_unique

    assert existing_recommendations["movieId"].is_unique

    history = engine.personalized_engine.get_user_history(
        existing_user
    )

    assert not set(
        existing_recommendations["movieId"]
    ).intersection(
        set(history["movieId"])
    )

    assert popular_movies[
        "weighted_rating"
    ].is_monotonic_decreasing

    assert new_movie not in new_movie_recommendations[
        "movieId"
    ].values

    print("\n5. VALIDATION")

    print("Popularity recommendations: Passed")
    print("Existing user recommendations: Passed")
    print("New user cold-start handling: Passed")
    print("New movie fallback: Passed")
    print("Duplicate recommendations excluded: Passed")
    print("Previously rated movies excluded: Passed")
    print("Popularity ranking: Passed")
    print("Top K recommendation limit: Passed")

    print("\nPopularity model saved successfully.")
    print("Cold-start engine completed successfully.")

    print("=" * 75)


if __name__ == "__main__":
    main()