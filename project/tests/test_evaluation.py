import unittest
import pandas as pd
import numpy as np

from project.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR
)


class TestEvaluation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.baseline = pd.read_csv(
            MODELS_DIR
            / "baseline_evaluation_results.csv"
        )

        cls.optimized = pd.read_csv(
            MODELS_DIR
            / "optimized_evaluation_results.csv"
        )

        cls.comparison = pd.read_csv(
            MODELS_DIR / "model_comparison.csv"
        )

        cls.train = pd.read_csv(
            PROCESSED_DATA_DIR / "train_ratings.csv"
        )

        cls.test = pd.read_csv(
            PROCESSED_DATA_DIR / "test_ratings.csv"
        )

    def test_baseline_models(self):

        self.assertEqual(
            set(self.baseline["model"]),
            {"item", "user"}
        )

    def test_optimized_models(self):

        self.assertEqual(
            set(self.optimized["model"]),
            {"item", "user"}
        )

    def test_precision_range(self):

        self.assertTrue(
            self.optimized["precision_at_k"]
            .between(0, 1)
            .all()
        )

    def test_recall_range(self):

        self.assertTrue(
            self.optimized["recall_at_k"]
            .between(0, 1)
            .all()
        )

    def test_rmse_range(self):

        self.assertTrue(
            np.isfinite(
                self.optimized["rmse"]
            ).all()
        )

        self.assertTrue(
            (self.optimized["rmse"] >= 0).all()
        )

    def test_mae_range(self):

        self.assertTrue(
            np.isfinite(
                self.optimized["mae"]
            ).all()
        )

        self.assertTrue(
            (self.optimized["mae"] >= 0).all()
        )

    def test_recommendation_coverage(self):

        self.assertTrue(
            self.optimized[
                "recommendation_coverage"
            ].between(0, 100).all()
        )

    def test_prediction_coverage(self):

        self.assertTrue(
            self.optimized[
                "prediction_coverage"
            ].between(0, 100).all()
        )

    def test_no_overlapping_interactions(self):

        overlap = self.train.merge(
            self.test,
            on=["userId", "movieId"]
        )

        self.assertTrue(overlap.empty)

    def test_model_comparison(self):

        self.assertEqual(
            len(self.comparison),
            12
        )

    def test_prediction_counts(self):

        self.assertTrue(
            (
                self.optimized["predicted_ratings"]
                <= self.optimized["total_test_ratings"]
            ).all()
        )

    def test_rmse_greater_than_mae(self):

        self.assertTrue(
            (
                self.optimized["rmse"]
                >= self.optimized["mae"]
            ).all()
        )


if __name__ == "__main__":
    unittest.main()