import unittest

from fastapi.testclient import TestClient
from backend.app.main import app


class TestMovieAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def search_movies(self, title, limit=20):
        response = self.client.get(
            "/api/movies/search",
            params={"title": title, "limit": limit}
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def similar_movies(self, movie_id=1, top_k=5):
        response = self.client.get(
            f"/api/movies/{movie_id}/similar",
            params={"top_k": top_k}
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_movie_search(self):
        data = self.search_movies("Toy Story")
        self.assertGreater(data["total_matches"], 0)
        self.assertGreater(len(data["movies"]), 0)

    def test_case_insensitive_search(self):
        first = self.search_movies("Toy Story")
        second = self.search_movies("toy story")
        self.assertEqual(first["movies"], second["movies"])

    def test_search_result_fields(self):
        data = self.search_movies("Toy Story")
        self.assertGreater(len(data["movies"]), 0)

        for movie in data["movies"]:
            self.assertIn("movieId", movie)
            self.assertIn("title", movie)
            self.assertIn("genres", movie)

    def test_search_title_matching(self):
        data = self.search_movies("Toy Story")
        self.assertGreater(len(data["movies"]), 0)

        for movie in data["movies"]:
            self.assertIn("toy story", movie["title"].lower())

    def test_unknown_movie_search(self):
        data = self.search_movies("xyzunknownmovie123456")
        self.assertEqual(data["total_matches"], 0)
        self.assertEqual(data["movies"], [])

    def test_similar_movies(self):
        data = self.similar_movies()

        self.assertEqual(data["movie_id"], 1)
        self.assertEqual(data["requested_count"], 5)
        self.assertEqual(data["total_recommendations"], 5)
        self.assertEqual(len(data["recommendations"]), 5)

    def test_similarity_score_range(self):
        data = self.similar_movies()

        for movie in data["recommendations"]:
            self.assertGreaterEqual(movie["similarity"], 0)
            self.assertLessEqual(movie["similarity"], 1)

    def test_similarity_ranking(self):
        data = self.similar_movies(top_k=10)

        scores = [
            movie["similarity"]
            for movie in data["recommendations"]
        ]

        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_exclude_source_movie(self):
        data = self.similar_movies(top_k=10)

        movie_ids = [
            movie["movieId"]
            for movie in data["recommendations"]
        ]

        self.assertNotIn(1, movie_ids)

    def test_no_duplicate_similar_movies(self):
        data = self.similar_movies(top_k=10)

        movie_ids = [
            movie["movieId"]
            for movie in data["recommendations"]
        ]

        self.assertEqual(len(movie_ids), len(set(movie_ids)))

    def test_invalid_movie_id(self):
        response = self.client.get("/api/movies/abc/similar")
        self.assertEqual(response.status_code, 422)

    def test_invalid_top_k(self):
        response = self.client.get(
            "/api/movies/1/similar",
            params={"top_k": 0}
        )
        self.assertEqual(response.status_code, 422)

    def test_unknown_movie_id(self):
        response = self.client.get("/api/movies/999999/similar")
        self.assertEqual(response.status_code, 404)

    def test_empty_search_title(self):
        response = self.client.get(
            "/api/movies/search",
            params={"title": ""}
        )
        self.assertEqual(response.status_code, 422)

    def test_search_limit(self):
        data = self.search_movies("Toy Story", limit=1)
        self.assertGreater(data["total_matches"], 1)
        self.assertEqual(len(data["movies"]), 1)

    def test_invalid_search_limit(self):
        response = self.client.get(
            "/api/movies/search",
            params={"title": "Toy Story", "limit": 0}
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
