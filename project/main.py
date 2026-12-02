import pandas as pd

from project.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    TOP_K
)

from project.src.optimized_recommender import (
    OptimizedRecommender
)

from project.src.popularity import (
    PopularityRecommender
)

from project.src.similarity import MovieSimilarity


class MovieRecommendationApplication:

    """Interactive movie recommendation application."""

    def __init__(self):

        print("\nLoading recommendation models...")

        self.engine = OptimizedRecommender()

        self.popularity = PopularityRecommender()

        self.similarity = MovieSimilarity()

        print("All recommendation models loaded.")

    @staticmethod
    def heading(title):

        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)

    @staticmethod
    def display_results(results):

        if results.empty:

            print("\nNo results found.")

            return

        results = results.copy()

        results.insert(
            0,
            "Rank",
            range(1, len(results) + 1)
        )

        print(
            results.round(4).to_string(
                index=False
            )
        )

    @staticmethod
    def read_positive_integer(message):

        value = int(input(message).strip())

        if value <= 0:

            raise ValueError(
                "Please enter a positive integer."
            )

        return value

    def read_top_k(self):

        value = input(
            f"Number of recommendations "
            f"[default {TOP_K}]: "
        ).strip()

        if not value:

            return TOP_K

        top_k = int(value)

        if not 1 <= top_k <= 100:

            raise ValueError(
                "Enter a number between 1 and 100."
            )

        return top_k

    def show_menu(self):

        self.heading(
            "MOVIE RECOMMENDATION SYSTEM"
        )

        print("1. Search Movies")

        print("2. View User Rating History")

        print("3. Item-Based Recommendations")

        print("4. User-Based Recommendations")

        print("5. Find Similar Movies")

        print("6. Top Popular Movies")

        print("7. New User Recommendations")

        print("8. Model Evaluation Results")

        print("9. Baseline vs Optimized Comparison")

        print("10. Dataset and System Information")

        print("0. Exit Application")

        print("=" * 80)

    def search_movies(self):

        self.heading("SEARCH MOVIES")

        title = input(
            "Enter movie title: "
        ).strip()

        if not title:

            raise ValueError(
                "Movie title cannot be empty."
            )

        results = self.similarity.search_movies(
            title
        )

        print("\nMovies found:", len(results))

        self.display_results(
            results.head(20)
        )

    def show_user_history(self):

        self.heading("USER RATING HISTORY")

        user_id = self.read_positive_integer(
            "Enter User ID: "
        )

        history = self.engine.get_user_history(
            user_id
        )

        if history.empty:

            print(
                "\nNo rating history found "
                "for this user."
            )

            return

        print("\nUser ID:", user_id)

        print(
            "Total Rated Movies:",
            len(history)
        )

        print(
            "Average Rating:",
            round(history["rating"].mean(), 4)
        )

        self.display_results(
            history.head(20)
        )

    def personalized_recommendations(
        self,
        method="item"
    ):

        self.heading(
            f"{method.upper()}-BASED "
            "PERSONALIZED RECOMMENDATIONS"
        )

        user_id = self.read_positive_integer(
            "Enter User ID: "
        )

        top_k = self.read_top_k()

        history = self.engine.get_user_history(
            user_id
        )

        rated_movies = set(
            history["movieId"]
        )

        results = self.engine.recommend(
            user_id,
            method=method,
            top_k=top_k
        )

        columns = [
            "movieId",
            "title",
            "genres",
            "score",
            "recommendation_type"
        ]

        results = results.rename(
            columns={
                "predicted_rating": "score"
            }
        )

        results["recommendation_type"] = method

        results = results[columns]

        remaining = top_k - len(results)

        # Popularity fallback for new users
        # and insufficient personalized results
        if remaining > 0:

            excluded_movies = rated_movies.union(
                set(results["movieId"])
            )

            fallback = self.popularity.recommend(
                top_k=remaining,
                exclude_movies=excluded_movies
            )

            fallback = fallback.rename(
                columns={
                    "weighted_rating": "score"
                }
            )

            fallback[
                "recommendation_type"
            ] = "popularity"

            results = pd.concat(
                [
                    results,
                    fallback[columns]
                ],
                ignore_index=True
            )

        print("\nUser ID:", user_id)

        print(
            "Recommendations:",
            len(results)
        )

        if history.empty:

            print(
                "New user detected. "
                "Using popularity recommendations."
            )

        self.display_results(results)

    def find_similar_movies(self):

        self.heading("SIMILAR MOVIES")

        title = input(
            "Enter movie title: "
        ).strip()

        if not title:

            raise ValueError(
                "Movie title cannot be empty."
            )

        matches = self.similarity.search_movies(
            title
        )

        if matches.empty:

            print("\nMovie not found.")

            print(
                "Showing popular movie alternatives."
            )

            self.display_results(
                self.popularity.recommend(
                    top_k=TOP_K
                )
            )

            return

        print("\nMatching movies:")

        self.display_results(
            matches.head(20)
        )

        movie_id = self.read_positive_integer(
            "\nEnter Movie ID: "
        )

        if movie_id not in matches["movieId"].values:

            raise ValueError(
                "Select a Movie ID from "
                "the matching results."
            )

        top_k = self.read_top_k()

        results = self.similarity.get_similar_movies(
            movie_id,
            top_k=top_k
        )

        if results.empty:

            print(
                "\nInsufficient movie similarity data."
            )

            print(
                "Showing popular movie alternatives."
            )

            results = self.popularity.recommend(
                top_k=top_k,
                exclude_movies=[movie_id]
            )

        self.display_results(results)

    def show_popular_movies(self):

        self.heading("TOP POPULAR MOVIES")

        top_k = self.read_top_k()

        results = self.popularity.recommend(
            top_k=top_k
        )

        self.display_results(results)

    def new_user_recommendations(self):

        self.heading("NEW USER RECOMMENDATIONS")

        print(
            "No previous rating history is required."
        )

        top_k = self.read_top_k()

        results = self.popularity.recommend(
            top_k=top_k
        )

        results[
            "recommendation_type"
        ] = "popularity"

        self.display_results(results)

    def show_evaluation_results(self):

        self.heading("MODEL EVALUATION RESULTS")

        results = pd.read_csv(
            MODELS_DIR
            / "optimized_evaluation_results.csv"
        )

        columns = [
            "model",
            "precision_at_k",
            "recall_at_k",
            "rmse",
            "mae",
            "recommendation_coverage",
            "prediction_coverage"
        ]

        print(
            results[columns]
            .round(6)
            .to_string(index=False)
        )

        print(
            "\nPrecision and Recall: Higher is better."
        )

        print(
            "RMSE and MAE: Lower is better."
        )

        print(
            "Coverage values are percentages."
        )

        print(
            "Results represent offline evaluation."
        )

    def show_model_comparison(self):

        self.heading(
            "BASELINE VS OPTIMIZED COMPARISON"
        )

        comparison = pd.read_csv(
            MODELS_DIR / "model_comparison.csv"
        )

        print(
            comparison.round(6)
            .to_string(index=False)
        )

    def show_system_information(self):

        self.heading(
            "DATASET AND SYSTEM INFORMATION"
        )

        movies = pd.read_csv(
            PROCESSED_DATA_DIR
            / "cleaned_movies.csv"
        )

        ratings = pd.read_csv(
            PROCESSED_DATA_DIR
            / "cleaned_ratings.csv"
        )

        train = pd.read_csv(
            PROCESSED_DATA_DIR
            / "train_ratings.csv"
        )

        test = pd.read_csv(
            PROCESSED_DATA_DIR
            / "test_ratings.csv"
        )

        print("Dataset: MovieLens Latest Small")

        print("Total Movies:", len(movies))

        print(
            "Total Users:",
            ratings["userId"].nunique()
        )

        print("Total Ratings:", len(ratings))

        print("Training Ratings:", len(train))

        print("Testing Ratings:", len(test))

        print(
            "User-Item Matrix:",
            self.engine.matrix.shape
        )

        print(
            "Item Similarity Matrix:",
            self.engine.item_similarity.shape
        )

        print(
            "User Similarity Matrix:",
            self.engine.user_similarity.shape
        )

        print(
            "Global Training Rating:",
            round(self.engine.global_mean, 4)
        )

        print(
            "\nRecommendation Methods:"
        )

        print("- Optimized Item-Based Filtering")

        print("- Optimized User-Based Filtering")

        print("- Cosine Movie Similarity")

        print("- Popularity-Based Recommendations")

        print("- Cold-Start Handling")

        print("\nSystem Status: ACTIVE")

    def run(self):

        while True:

            self.show_menu()

            try:

                choice = input(
                    "\nSelect an option: "
                ).strip()

                if choice == "1":

                    self.search_movies()

                elif choice == "2":

                    self.show_user_history()

                elif choice == "3":

                    self.personalized_recommendations(
                        method="item"
                    )

                elif choice == "4":

                    self.personalized_recommendations(
                        method="user"
                    )

                elif choice == "5":

                    self.find_similar_movies()

                elif choice == "6":

                    self.show_popular_movies()

                elif choice == "7":

                    self.new_user_recommendations()

                elif choice == "8":

                    self.show_evaluation_results()

                elif choice == "9":

                    self.show_model_comparison()

                elif choice == "10":

                    self.show_system_information()

                elif choice == "0":

                    print(
                        "\nThank you for using the "
                        "Movie Recommendation System."
                    )

                    print(
                        "Application closed successfully."
                    )

                    break

                else:

                    print(
                        "\nInvalid option. Try again."
                    )

                input(
                    "\nPress Enter to continue..."
                )

            except ValueError as error:

                print("\nInput Error:", error)

            except (KeyboardInterrupt, EOFError):

                print("\nApplication closed.")

                break


def main():

    try:

        application = (
            MovieRecommendationApplication()
        )

        application.run()

    except FileNotFoundError as error:

        print("\nRequired file not found:", error)

        print(
            "Run the training pipeline first:"
        )

        print("python -m project.train")


if __name__ == "__main__":

    main()