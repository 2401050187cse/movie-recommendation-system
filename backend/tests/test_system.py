import unittest

from fastapi.testclient import TestClient
from backend.app.main import app


class TestSystemAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["application"],
            "Movie Recommendation System API"
        )
        self.assertEqual(data["status"], "running")

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["status"], "healthy"
        )

    def test_swagger_documentation(self):
        response = self.client.get("/docs")

        self.assertEqual(response.status_code, 200)

    def test_openapi_schema(self):
        response = self.client.get("/openapi.json")

        self.assertEqual(response.status_code, 200)
        self.assertIn("paths", response.json())

    def test_system_information(self):
        response = self.client.get("/api/system/info")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total_movies"], 9742)
        self.assertEqual(data["total_users"], 610)
        self.assertEqual(data["total_ratings"], 100836)

    def test_train_test_counts(self):
        response = self.client.get("/api/system/info")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["training_ratings"] + data["testing_ratings"],
            data["total_ratings"]
        )

    def test_recommendation_methods(self):
        response = self.client.get("/api/system/info")

        self.assertEqual(response.status_code, 200)

        methods = response.json()["recommendation_methods"]

        self.assertIn(
            "Item-Based Collaborative Filtering", methods
        )
        self.assertIn(
            "User-Based Collaborative Filtering", methods
        )

    def test_invalid_endpoint(self):
        response = self.client.get("/invalid-endpoint")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)