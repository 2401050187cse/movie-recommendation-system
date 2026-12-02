import unittest

from project.src.popularity import (
    ColdStartRecommender
)


class TestColdStart(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = ColdStartRecommender()

        cls.new_user_results = cls.engine.recommend(
            999999,
            top_k=10
        )

        cls.existing_user_results = cls.engine.recommend(
            1,
            top_k=10
        )

        cls.new_movie_results = (
            cls.engine.recommend_for_movie(
                999999,
                top_k=10
            )
        )

    def test_new_user_recommendations(self):

        self.assertEqual(
            len(self.new_user_results),
            10
        )

    def test_new_user_popularity_fallback(self):

        self.assertTrue(
            (
                self.new_user_results[
                    "recommendation_type"
                ] == "popularity"
            ).all()
        )

    def test_existing_user_recommendations(self):

        self.assertEqual(
            len(self.existing_user_results),
            10
        )

    def test_new_movie_recommendations(self):

        self.assertEqual(
            len(self.new_movie_results),
            10
        )

    def test_new_movie_popularity_fallback(self):

        self.assertTrue(
            (
                self.new_movie_results[
                    "recommendation_type"
                ] == "popularity"
            ).all()
        )

    def test_no_duplicate_recommendations(self):

        for results in [
            self.new_user_results,
            self.existing_user_results,
            self.new_movie_results
        ]:

            self.assertTrue(
                results["movieId"].is_unique
            )

    def test_popularity_ranking(self):

        results = (
            self.engine.popularity_engine.recommend(
                top_k=10
            )
        )

        self.assertTrue(
            results["weighted_rating"]
            .is_monotonic_decreasing
        )

    def test_popularity_exclusion(self):

        results = (
            self.engine.popularity_engine.recommend(
                top_k=10,
                exclude_movies=[318]
            )
        )

        self.assertNotIn(
            318,
            results["movieId"].values
        )

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            self.engine.recommend(
                1,
                top_k=0
            )

    def test_previously_rated_movies_excluded(self):

        history = (
            self.engine.personalized_engine
            .get_user_history(1)
        )

        self.assertFalse(
            set(history["movieId"]).intersection(
                self.existing_user_results["movieId"]
            )
        )


if __name__ == "__main__":
    unittest.main()