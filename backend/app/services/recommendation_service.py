import pandas as pd

from project.src.optimized_recommender import OptimizedRecommender
from project.src.popularity import PopularityRecommender


class RecommendationService:

    def __init__(self):
        print("Loading machine learning recommendation models...")

        self.engine = OptimizedRecommender()
        self.popularity = PopularityRecommender()

        print("Recommendation models loaded successfully.")

    def get_user_history(self, user_id: int):
        history = self.engine.get_user_history(user_id)
        return history.to_dict(orient="records")

    def recommend(
        self,
        user_id: int,
        method: str = "item",
        top_k: int = 10,
    ):
        if method not in ("item", "user"):
            raise ValueError("Invalid recommendation method.")

        if not 1 <= top_k <= 100:
            raise ValueError("Top K must be between 1 and 100.")

        history = self.engine.get_user_history(user_id)
        rated_movies = set(history["movieId"])

        recommendations = self.engine.recommend(
            user_id=user_id,
            method=method,
            top_k=top_k,
        )

        recommendations = recommendations.rename(
            columns={"predicted_rating": "score"}
        )

        recommendations["recommendation_type"] = method

        columns = [
            "movieId",
            "title",
            "genres",
            "score",
            "recommendation_type",
        ]

        recommendations = recommendations[columns]

        remaining = top_k - len(recommendations)

        if remaining > 0:
            excluded_movies = rated_movies.union(
                set(recommendations["movieId"])
            )

            fallback = self.popularity.recommend(
                top_k=remaining,
                exclude_movies=excluded_movies,
            )

            fallback = fallback.rename(
                columns={"weighted_rating": "score"}
            )

            fallback["recommendation_type"] = "popularity"

            recommendations = pd.concat(
                [recommendations, fallback[columns]],
                ignore_index=True,
            )

        return recommendations.to_dict(orient="records")

    def get_popular_movies(self, top_k: int = 10):
        movies = self.popularity.recommend(top_k=top_k)
        return movies.to_dict(orient="records")