import unittest
import numpy as np

from project.src.recommender import MovieRecommender

from project.src.optimized_recommender import (
    OptimizedRecommender
)


class TestRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = OptimizedRecommender()

        cls.user_id = 1

        cls.history = cls.engine.get_user_history(
            cls.user_id
        )

        cls.item_results = cls.engine.recommend(
            cls.user_id,
            method="item",
            top_k=10
        )

        cls.user_results = cls.engine.recommend(
            cls.user_id,
            method="user",
            top_k=10
        )

    def test_item_recommendations(self):

        self.assertEqual(
            len(self.item_results),
            10
        )

    def test_user_recommendations(self):

        self.assertEqual(
            len(self.user_results),
            10
        )

    def test_no_duplicate_movies(self):

        for results in [
            self.item_results,
            self.user_results
        ]:

            self.assertTrue(
                results["movieId"].is_unique
            )

    def test_previously_rated_movies_excluded(self):

        rated_movies = set(
            self.history["movieId"]
        )

        for results in [
            self.item_results,
            self.user_results
        ]:

            self.assertFalse(
                rated_movies.intersection(
                    results["movieId"]
                )
            )

    def test_predicted_rating_range(self):

        for results in [
            self.item_results,
            self.user_results
        ]:

            self.assertTrue(
                results["predicted_rating"]
                .between(0.5, 5.0)
                .all()
            )

    def test_descending_ranking(self):

        for results in [
            self.item_results,
            self.user_results
        ]:

            self.assertTrue(
                results["ranking_score"]
                .is_monotonic_decreasing
            )

    def test_minimum_rating_count(self):

        self.assertTrue(
            (
                self.item_results["rating_count"]
                >= self.engine.minimum_movie_ratings
            ).all()
        )

    def test_minimum_support(self):

        self.assertTrue(
            (
                self.item_results["support"]
                >= self.engine.minimum_support
            ).all()
        )

    def test_unknown_user(self):

        results = self.engine.recommend(
            999999,
            top_k=10
        )

        self.assertTrue(results.empty)

    def test_invalid_method(self):

        with self.assertRaises(ValueError):

            self.engine.recommend(
                self.user_id,
                method="invalid"
            )

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            self.engine.recommend(
                self.user_id,
                top_k=0
            )

    def test_prediction_shape(self):

        scores = self.engine.predict_scores(
            self.user_id
        )

        self.assertEqual(
            len(scores),
            self.engine.matrix.shape[1]
        )

    def test_unknown_user_predictions(self):

        scores = self.engine.predict_scores(
            999999
        )

        self.assertTrue(
            np.isnan(scores).all()
        )


if __name__ == "__main__":
    unittest.main()