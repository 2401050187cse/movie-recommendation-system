from scipy.sparse import load_npz, save_npz
from sklearn.metrics.pairwise import cosine_similarity

from project.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR
)


def train_user_based(matrix):
    """Calculate similarity between users."""

    user_similarity = cosine_similarity(
        matrix,
        dense_output=False
    ).tocsr()

    # Remove self-similarity
    user_similarity.setdiag(0)
    user_similarity.eliminate_zeros()

    return user_similarity


def train_user_model():

    matrix = load_npz(
        PROCESSED_DATA_DIR / "user_item_matrix.npz"
    )

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("USER-BASED COLLABORATIVE FILTERING")
    print("=" * 60)

    print("\nTraining Matrix:", matrix.shape)

    user_similarity = train_user_based(matrix)

    print("User Similarity Shape:", user_similarity.shape)
    print("Nonzero Similarities:", user_similarity.nnz)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_npz(
        MODELS_DIR / "user_similarity.npz",
        user_similarity
    )

    print("\nUser-based model saved successfully.")
    print("=" * 60)

    return user_similarity


if __name__ == "__main__":
    train_user_model()