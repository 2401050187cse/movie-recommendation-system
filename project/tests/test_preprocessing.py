import unittest
import pandas as pd

from project.config import PROCESSED_DATA_DIR

from project.src.preprocessing import (
    clean_movies,
    clean_ratings
)


class TestPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.movies = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_movies.csv"
        )

        cls.ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_ratings.csv"
        )

    def test_movies_not_empty(self):

        self.assertFalse(self.movies.empty)

    def test_ratings_not_empty(self):

        self.assertFalse(self.ratings.empty)

    def test_movie_missing_values(self):

        self.assertEqual(
            self.movies.isnull().sum().sum(),
            0
        )

    def test_rating_missing_values(self):

        self.assertEqual(
            self.ratings.isnull().sum().sum(),
            0
        )

    def test_unique_movie_ids(self):

        self.assertTrue(
            self.movies["movieId"].is_unique
        )

    def test_duplicate_interactions(self):

        self.assertEqual(
            self.ratings.duplicated(
                subset=["userId", "movieId"]
            ).sum(),
            0
        )

    def test_rating_range(self):

        self.assertTrue(
            self.ratings["rating"]
            .between(0.5, 5.0)
            .all()
        )

    def test_valid_movie_references(self):

        self.assertTrue(
            self.ratings["movieId"]
            .isin(self.movies["movieId"])
            .all()
        )

    def test_clean_movies_removes_duplicates(self):

        sample = pd.concat(
            [self.movies.head(2)] * 2,
            ignore_index=True
        )

        cleaned = clean_movies(sample)

        self.assertEqual(len(cleaned), 2)

    def test_clean_ratings_removes_invalid_rating(self):

        sample = self.ratings.head(2).copy()

        sample.loc[sample.index[0], "rating"] = 6.0

        cleaned = clean_ratings(
            sample,
            self.movies
        )

        self.assertEqual(len(cleaned), 1)


if __name__ == "__main__":
    unittest.main()