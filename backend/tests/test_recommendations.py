import unittest

from fastapi.testclient import TestClient
from backend.app.main import app


class TestRecommendationAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_item_based_recommendations(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "item", "top_k": 5}
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["user_id"], 1)
        self.assertEqual(data["method"], "item")
        self.assertEqual(data["total_recommendations"], 5)

    def test_user_based_recommendations(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "user", "top_k": 5}
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["method"], "user")
        self.assertEqual(data["total_recommendations"], 5)

    def test_new_user_cold_start(self):
        response = self.client.get(
            "/api/recommendations/9999",
            params={"method": "item", "top_k": 5}
        )

        self.assertEqual(response.status_code, 200)

        recommendations = response.json()["recommendations"]

        self.assertEqual(len(recommendations), 5)

        for movie in recommendations:
            self.assertEqual(
                movie["recommendation_type"],
                "popularity"
            )

    def test_recommendation_count(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "item", "top_k": 10}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            len(response.json()["recommendations"]), 10
        )

    def test_no_duplicate_recommendations(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "item", "top_k": 10}
        )

        self.assertEqual(response.status_code, 200)

        movies = response.json()["recommendations"]
        movie_ids = [movie["movieId"] for movie in movies]

        self.assertEqual(
            len(movie_ids), len(set(movie_ids))
        )

    def test_recommendation_score_range(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "item", "top_k": 10}
        )

        self.assertEqual(response.status_code, 200)

        for movie in response.json()["recommendations"]:
            self.assertGreaterEqual(movie["score"], 0.5)
            self.assertLessEqual(movie["score"], 5.0)

    def test_user_rating_history(self):
        response = self.client.get(
            "/api/users/1/history"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["user_id"], 1)
        self.assertEqual(data["total_ratings"], 186)
        self.assertEqual(len(data["history"]), 186)

    def test_exclude_previously_rated_movies(self):
        history_response = self.client.get(
            "/api/users/1/history"
        )

        recommendation_response = self.client.get(
            "/api/recommendations/1",
            params={"method": "item", "top_k": 10}
        )

        self.assertEqual(history_response.status_code, 200)
        self.assertEqual(
            recommendation_response.status_code, 200
        )

        rated_movies = {
            movie["movieId"]
            for movie in history_response.json()["history"]
        }

        recommended_movies = {
            movie["movieId"]
            for movie in recommendation_response.json()[
                "recommendations"
            ]
        }

        self.assertTrue(
            rated_movies.isdisjoint(recommended_movies)
        )

    def test_popular_movies(self):
        response = self.client.get(
            "/api/popular",
            params={"top_k": 5}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["total_recommendations"], 5
        )

    def test_popularity_ranking(self):
        response = self.client.get(
            "/api/popular",
            params={"top_k": 10}
        )

        self.assertEqual(response.status_code, 200)

        scores = [
            movie["weighted_rating"]
            for movie in response.json()["recommendations"]
        ]

        self.assertEqual(
            scores, sorted(scores, reverse=True)
        )

    def test_invalid_method(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "invalid", "top_k": 5}
        )

        self.assertIn(response.status_code, [400, 422])

    def test_invalid_top_k(self):
        response = self.client.get(
            "/api/recommendations/1",
            params={"method": "item", "top_k": 0}
        )

        self.assertIn(response.status_code, [400, 422])

    def test_invalid_user_id(self):
        response = self.client.get(
            "/api/recommendations/abc"
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)