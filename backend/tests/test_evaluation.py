import unittest
import math

from fastapi.testclient import TestClient
from backend.app.main import app


class TestEvaluationAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def get_evaluation(self):
        response = self.client.get("/api/evaluation")

        self.assertEqual(response.status_code, 200)

        return response.json()

    def get_comparison(self):
        response = self.client.get(
            "/api/evaluation/comparison"
        )

        self.assertEqual(response.status_code, 200)

        return response.json()

    def test_evaluation_endpoint(self):
        data = self.get_evaluation()

        self.assertIn("results", data)
        self.assertEqual(data["total_models"], 2)

    def test_optimized_model_type(self):
        data = self.get_evaluation()

        self.assertEqual(
            data["model_type"], "optimized"
        )

    def test_evaluation_models(self):
        data = self.get_evaluation()

        models = {
            result["model"]
            for result in data["results"]
        }

        self.assertEqual(models, {"item", "user"})

    def test_evaluation_fields(self):
        data = self.get_evaluation()

        required_fields = [
            "model",
            "top_k",
            "precision_at_k",
            "recall_at_k",
            "rmse",
            "mae",
            "recommendation_coverage",
            "prediction_coverage",
            "evaluated_users",
            "predicted_ratings",
            "total_test_ratings",
            "unique_recommended_movies"
        ]

        for result in data["results"]:
            for field in required_fields:
                self.assertIn(field, result)

    def test_precision_range(self):
        data = self.get_evaluation()

        for result in data["results"]:
            self.assertGreaterEqual(
                result["precision_at_k"], 0
            )
            self.assertLessEqual(
                result["precision_at_k"], 1
            )

    def test_recall_range(self):
        data = self.get_evaluation()

        for result in data["results"]:
            self.assertGreaterEqual(
                result["recall_at_k"], 0
            )
            self.assertLessEqual(
                result["recall_at_k"], 1
            )

    def test_rmse_values(self):
        data = self.get_evaluation()

        for result in data["results"]:
            self.assertTrue(
                math.isfinite(result["rmse"])
            )
            self.assertGreaterEqual(
                result["rmse"], 0
            )

    def test_mae_values(self):
        data = self.get_evaluation()

        for result in data["results"]:
            self.assertTrue(
                math.isfinite(result["mae"])
            )
            self.assertGreaterEqual(
                result["mae"], 0
            )
            self.assertLessEqual(
                result["mae"], result["rmse"]
            )

    def test_recommendation_coverage(self):
        data = self.get_evaluation()

        for result in data["results"]:
            coverage = result["recommendation_coverage"]

            self.assertGreaterEqual(coverage, 0)
            self.assertLessEqual(coverage, 100)

    def test_prediction_coverage(self):
        data = self.get_evaluation()

        for result in data["results"]:
            coverage = result["prediction_coverage"]

            self.assertGreaterEqual(coverage, 0)
            self.assertLessEqual(coverage, 100)

            expected = (
                result["predicted_ratings"]
                / result["total_test_ratings"]
            ) * 100

            self.assertAlmostEqual(
                coverage, expected, places=4
            )

    def test_evaluated_users(self):
        data = self.get_evaluation()

        for result in data["results"]:
            self.assertGreater(
                result["evaluated_users"], 0
            )
            self.assertLessEqual(
                result["evaluated_users"], 610
            )

    def test_rating_counts(self):
        data = self.get_evaluation()

        for result in data["results"]:
            self.assertEqual(
                result["total_test_ratings"], 19940
            )
            self.assertGreater(
                result["predicted_ratings"], 0
            )
            self.assertLessEqual(
                result["predicted_ratings"],
                result["total_test_ratings"]
            )

    def test_comparison_endpoint(self):
        data = self.get_comparison()

        self.assertEqual(
            data["total_comparisons"], 12
        )
        self.assertEqual(
            len(data["comparison"]), 12
        )

    def test_comparison_fields(self):
        data = self.get_comparison()

        required_fields = [
            "model",
            "metric",
            "baseline",
            "optimized",
            "difference",
            "status"
        ]

        for result in data["comparison"]:
            for field in required_fields:
                self.assertIn(field, result)

    def test_comparison_models(self):
        data = self.get_comparison()

        models = {
            result["model"]
            for result in data["comparison"]
        }

        self.assertEqual(models, {"item", "user"})

    def test_comparison_metrics(self):
        data = self.get_comparison()

        expected_metrics = {
            "precision_at_k",
            "recall_at_k",
            "rmse",
            "mae",
            "recommendation_coverage",
            "prediction_coverage"
        }

        for model in ["item", "user"]:
            metrics = {
                result["metric"]
                for result in data["comparison"]
                if result["model"] == model
            }

            self.assertEqual(metrics, expected_metrics)

    def test_optimized_precision_improvement(self):
        data = self.get_comparison()

        results = [
            result
            for result in data["comparison"]
            if result["metric"] == "precision_at_k"
        ]

        self.assertEqual(len(results), 2)

        for result in results:
            self.assertGreater(
                result["optimized"],
                result["baseline"]
            )

    def test_optimized_rmse_improvement(self):
        data = self.get_comparison()

        results = [
            result
            for result in data["comparison"]
            if result["metric"] == "rmse"
        ]

        self.assertEqual(len(results), 2)

        for result in results:
            self.assertLess(
                result["optimized"],
                result["baseline"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
