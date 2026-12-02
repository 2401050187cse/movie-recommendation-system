import pandas as pd

from project.config import (
    PROCESSED_DATA_DIR,
    TEST_SIZE
)


def split_ratings(ratings, test_size=TEST_SIZE):
    """Split ratings chronologically for each user."""

    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")

    train_parts = []
    test_parts = []

    for user_id, group in ratings.groupby("userId"):

        group = group.sort_values("timestamp")

        if len(group) < 2:
            train_parts.append(group)
            continue

        test_count = max(
            1, int(len(group) * test_size)
        )

        test_count = min(
            test_count, len(group) - 1
        )

        split_index = len(group) - test_count

        train_parts.append(
            group.iloc[:split_index]
        )

        test_parts.append(
            group.iloc[split_index:]
        )

    train_data = pd.concat(
        train_parts, ignore_index=True
    )

    test_data = (
        pd.concat(test_parts, ignore_index=True)
        if test_parts
        else ratings.iloc[:0].copy()
    )

    return train_data, test_data


def save_train_test_data():

    ratings = pd.read_csv(
        PROCESSED_DATA_DIR / "cleaned_ratings.csv"
    )

    train_data, test_data = split_ratings(ratings)

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("TRAIN-TEST SPLITTING")
    print("=" * 60)

    print("\nTotal Ratings:", len(ratings))
    print("Training Ratings:", len(train_data))
    print("Testing Ratings:", len(test_data))

    print(
        "Training Percentage:",
        round(len(train_data) / len(ratings) * 100, 2)
    )

    print(
        "Testing Percentage:",
        round(len(test_data) / len(ratings) * 100, 2)
    )

    print(
        "\nTraining Users:",
        train_data["userId"].nunique()
    )

    print(
        "Testing Users:",
        test_data["userId"].nunique()
    )

    # Check for overlapping user-movie interactions
    overlap = train_data.merge(
        test_data,
        on=["userId", "movieId"]
    )

    print("Overlapping Interactions:", len(overlap))

    assert len(overlap) == 0
    assert len(train_data) + len(test_data) == len(ratings)

    assert set(test_data["userId"]).issubset(
        set(train_data["userId"])
    )

    # Verify chronological ordering per user
    latest_train = train_data.groupby("userId")[
        "timestamp"
    ].max()

    earliest_test = test_data.groupby("userId")[
        "timestamp"
    ].min()

    assert (
        latest_train.loc[earliest_test.index]
        <= earliest_test
    ).all()

    train_data.to_csv(
        PROCESSED_DATA_DIR / "train_ratings.csv",
        index=False
    )

    test_data.to_csv(
        PROCESSED_DATA_DIR / "test_ratings.csv",
        index=False
    )

    print("\nTrain-test validation passed.")
    print("Training and testing datasets saved.")
    print("=" * 60)

    return train_data, test_data


if __name__ == "__main__":
    save_train_test_data()