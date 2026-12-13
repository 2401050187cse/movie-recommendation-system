from project.src.similarity import MovieSimilarity


class MovieService:

    def __init__(self):
        print("Loading movie similarity model...")

        self.similarity_engine = MovieSimilarity()

        print("Movie similarity model loaded successfully.")

    def search_movies(self, title: str, limit: int = 20):

        title = title.strip()

        if not title:
            raise ValueError("Movie title cannot be empty.")

        results = self.similarity_engine.search_movies(title)

        return {
            "query": title,
            "total_matches": len(results),
            "movies": results.head(limit).to_dict(
                orient="records"
            ),
        }

    def get_similar_movies(
        self,
        movie_id: int,
        top_k: int = 10,
    ):

        results = self.similarity_engine.get_similar_movies(
            movie_id=movie_id,
            top_k=top_k,
        )

        return results.to_dict(orient="records")

    def movie_exists(self, movie_id: int):

        return movie_id in self.similarity_engine.movie_mapping