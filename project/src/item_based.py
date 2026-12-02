import numpy as np
import pandas as pd

from scipy.sparse import load_npz, save_npz
from sklearn.metrics.pairwise import cosine_similarity

from project.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR
)


def train_item_based(matrix):
    """Calculate similarity between movies."""

    item_matrix = matrix.T.tocsr()

    item_similarity = cosine_similarity(
        item_matrix,
        dense_output=False
    ).tocsr()

    # Remove self-similarity
    item_similarity.setdiag(0)
    item_similarity.eliminate_zeros()

    return item_similarity


def train_item_model():

    matrix = load_npz(
        PROCESSED_DATA_DIR / "user_item_matrix.npz"
    )

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("ITEM-BASED COLLABORATIVE FILTERING")
    print("=" * 60)

    print("\nTraining Matrix:", matrix.shape)

    item_similarity = train_item_based(matrix)

    print("Item Similarity Shape:", item_similarity.shape)
    print("Nonzero Similarities:", item_similarity.nnz)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_npz(
        MODELS_DIR / "item_similarity.npz",
        item_similarity
    )

    print("\nItem-based model saved successfully.")
    print("=" * 60)

    return item_similarity


if __name__ == "__main__":
    train_item_model()