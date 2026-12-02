import json
import pandas as pd

from scipy.sparse import csr_matrix, save_npz

from project.config import PROCESSED_DATA_DIR


def create_user_item_matrix(ratings, movies):

    user_ids = sorted(
        ratings["userId"].unique().tolist()
    )

    movie_ids = sorted(
        movies["movieId"].unique().tolist()
    )

    user_mapping = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    movie_mapping = {
        movie_id: index
        for index, movie_id in enumerate(movie_ids)
    }

    row_indices = ratings["userId"].map(
        user_mapping
    )

    column_indices = ratings["movieId"].map(
        movie_mapping
    )

    rating_values = ratings["rating"].to_numpy()

    matrix = csr_matrix(
        (
            rating_values,
            (row_indices, column_indices)
        ),
        shape=(len(user_ids), len(movie_ids)),
        dtype="float32"
    )

    return matrix, user_mapping, movie_mapping


def build_matrix():

    movies = pd.read_csv(
        PROCESSED_DATA_DIR / "cleaned_movies.csv"
    )

    train_ratings = pd.read_csv(
        PROCESSED_DATA_DIR / "train_ratings.csv"
    )

    matrix, user_mapping, movie_mapping = (
        create_user_item_matrix(
            train_ratings,
            movies
        )
    )

    total_cells = matrix.shape[0] * matrix.shape[1]

    sparsity = (
        1 - matrix.nnz / total_cells
    ) * 100

    sparse_memory = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    dense_memory = total_cells * matrix.dtype.itemsize

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("SPARSE USER-ITEM INTERACTION MATRIX")
    print("=" * 60)

    print("\nMatrix Shape:", matrix.shape)
    print("Total Users:", matrix.shape[0])
    print("Total Movies:", matrix.shape[1])
    print("Total Possible Interactions:", total_cells)
    print("Existing Ratings:", matrix.nnz)

    print(
        "Missing Interactions:",
        total_cells - matrix.nnz
    )

    print("Sparsity:", round(sparsity, 2), "%")

    print(
        "\nSparse Memory:",
        round(sparse_memory / 1024**2, 2),
        "MB"
    )

    print(
        "Equivalent Dense Memory:",
        round(dense_memory / 1024**2, 2),
        "MB"
    )

    assert matrix.nnz == len(train_ratings)

    save_npz(
        PROCESSED_DATA_DIR / "user_item_matrix.npz",
        matrix
    )

    with open(
        PROCESSED_DATA_DIR / "user_mapping.json",
        "w"
    ) as file:
        json.dump(user_mapping, file, indent=4)

    with open(
        PROCESSED_DATA_DIR / "movie_mapping.json",
        "w"
    ) as file:
        json.dump(movie_mapping, file, indent=4)

    print("\nSparse matrix saved successfully.")
    print("User and movie mappings saved successfully.")
    print("=" * 60)

    return matrix, user_mapping, movie_mapping


if __name__ == "__main__":
    build_matrix()