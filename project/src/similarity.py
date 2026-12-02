import json
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from project.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TOP_K
)


class MovieSimilarity:
    """Retrieve similar movies using cosine similarity."""

    def __init__(self):

        # Load movie details
        self.movies = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_movies.csv"
        )

        # Load trained item similarity matrix
        self.item_similarity = load_npz(
            MODELS_DIR / "item_similarity.npz"
        ).tocsr()

        # Load movie ID mapping
        with open(
            PROCESSED_DATA_DIR / "movie_mapping.json",
            "r"
        ) as file:

            self.movie_mapping = {
                int(key): value
                for key, value in json.load(file).items()
            }

        # Reverse mapping
        self.reverse_movie_mapping = {
            index: movie_id
            for movie_id, index
            in self.movie_mapping.items()
        }

        # Validate model dimensions
        assert self.item_similarity.shape == (
            len(self.movie_mapping),
            len(self.movie_mapping)
        )

    def search_movies(self, title):

        """Search movies by title."""

        return self.movies[
            self.movies["title"].str.contains(
                title,
                case=False,
                regex=False,
                na=False
            )
        ]

    def get_similar_movies(self, movie_id, top_k=TOP_K):

        """Return the most similar movies."""

        columns = [
            "movieId",
            "title",
            "genres",
            "similarity"
        ]

        if top_k <= 0:
            raise ValueError("Top K must be positive.")

        if movie_id not in self.movie_mapping:
            return pd.DataFrame(columns=columns)

        movie_index = self.movie_mapping[movie_id]

        # Retrieve similarity scores
        similarity_row = self.item_similarity.getrow(
            movie_index
        )

        indices = similarity_row.indices
        scores = similarity_row.data

        # Remove self-similarity and invalid scores
        valid = (
            (indices != movie_index)
            & (scores > 0)
            & np.isfinite(scores)
        )

        indices = indices[valid]
        scores = scores[valid]

        # Sort by similarity in descending order
        sorted_positions = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        recommendations = []

        for position in sorted_positions:

            similar_index = int(indices[position])

            similar_movie_id = (
                self.reverse_movie_mapping[similar_index]
            )

            recommendations.append({
                "movieId": similar_movie_id,
                "similarity": float(
                    np.clip(scores[position], 0, 1)
                )
            })

        if not recommendations:
            return pd.DataFrame(columns=columns)

        results = pd.DataFrame(recommendations)

        results = results.merge(
            self.movies,
            on="movieId",
            how="inner"
        )

        results = results[columns]

        return results.sort_values(
            "similarity",
            ascending=False
        ).reset_index(drop=True)


def main():

    print("=" * 70)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("MOVIE SIMILARITY ENGINE")
    print("=" * 70)

    engine = MovieSimilarity()

    print("\nMovie Similarity Matrix:")
    print(engine.item_similarity.shape)

    # Search for a movie
    movie_title = "Toy Story (1995)"

    matching_movies = engine.search_movies(
        movie_title
    )

    print("\n1. MOVIE SEARCH")
    print(matching_movies.to_string(index=False))

    if matching_movies.empty:
        print("Movie not found.")
        return

    movie_id = int(
        matching_movies.iloc[0]["movieId"]
    )

    print("\n2. SELECTED MOVIE")
    print("Movie ID:", movie_id)
    print("Movie Title:", movie_title)

    # Generate similar movies
    similar_movies = engine.get_similar_movies(
        movie_id,
        top_k=10
    )

    print("\n3. TOP 10 SIMILAR MOVIES")

    print(
        similar_movies.round(4).to_string(
            index=False
        )
    )

    # Validate recommendations
    assert movie_id not in similar_movies[
        "movieId"
    ].values

    assert similar_movies["similarity"].between(
        0, 1
    ).all()

    assert similar_movies["similarity"].is_monotonic_decreasing

    assert similar_movies["movieId"].is_unique

    assert len(similar_movies) <= 10

    print("\n4. VALIDATION")
    print("Self-recommendation excluded: Passed")
    print("Similarity score range: Passed")
    print("Descending ranking: Passed")
    print("Duplicate recommendations: Passed")
    print("Recommendation limit: Passed")

    print("\nMovie similarity engine completed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()