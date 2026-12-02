import numpy as np
import pandas as pd

from project.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    TOP_K
)

from project.src.evaluation import (
    ModelEvaluator,
    print_results
)

from project.src.optimized_recommender import (
    OptimizedRecommender
)


class OptimizedModelEvaluator(ModelEvaluator):
    """Evaluate optimized recommendation models."""

    def __init__(self):

        self.engine = OptimizedRecommender()

        self.train_ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "train_ratings.csv"
        )

        self.test_ratings = pd.read_csv(
            PROCESSED_DATA_DIR / "test_ratings.csv"
        )

        self.total_movies = len(
            self.engine.movie_mapping
        )


def compare_models(baseline, optimized):

    metrics = [
        "precision_at_k",
        "recall_at_k",
        "rmse",
        "mae",
        "recommendation_coverage",
        "prediction_coverage"
    ]

    comparison = []

    for method in ["item", "user"]:

        old = baseline.loc[
            baseline["model"] == method
        ].iloc[0]

        new = optimized.loc[
            optimized["model"] == method
        ].iloc[0]

        for metric in metrics:

            old_value = float(old[metric])
            new_value = float(new[metric])

            difference = new_value - old_value

            # Lower error is better
            if metric in ["rmse", "mae"]:

                improvement = old_value - new_value

            else:

                improvement = new_value - old_value

            if np.isclose(
                improvement,
                0,
                atol=1e-10,
                rtol=0
            ):

                status = "Unchanged"

            elif improvement > 0:

                status = "Increased" if metric in [
                    "recommendation_coverage",
                    "prediction_coverage"
                ] else "Improved"

            else:

                status = "Decreased"

            comparison.append({

                "model": method,

                "metric": metric,

                "baseline": old_value,

                "optimized": new_value,

                "difference": difference,

                "status": status
            })

    return pd.DataFrame(comparison)


def main():

    print("=" * 80)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("OPTIMIZED MODEL EVALUATION")
    print("=" * 80)

    baseline_file = (
        MODELS_DIR
        / "baseline_evaluation_results.csv"
    )

    if not baseline_file.exists():

        raise FileNotFoundError(
            "Baseline evaluation results not found."
        )

    baseline = pd.read_csv(baseline_file)

    evaluator = OptimizedModelEvaluator()

    print("\n1. DATASET INFORMATION")

    print(
        "Training Ratings:",
        len(evaluator.train_ratings)
    )

    print(
        "Testing Ratings:",
        len(evaluator.test_ratings)
    )

    print(
        "Total Movies:",
        evaluator.total_movies
    )

    print("Top K:", TOP_K)

    print("\n2. DATA LEAKAGE VALIDATION")

    evaluator.validate_data_leakage()

    print("\n3. OPTIMIZED ITEM-BASED EVALUATION")

    item_results = evaluator.evaluate(
        method="item",
        top_k=TOP_K
    )

    print_results(item_results)

    print("\n4. OPTIMIZED USER-BASED EVALUATION")

    user_results = evaluator.evaluate(
        method="user",
        top_k=TOP_K
    )

    print_results(user_results)

    optimized_results = pd.DataFrame([
        item_results,
        user_results
    ])

    print("\n5. BASELINE VS OPTIMIZED COMPARISON")

    comparison = compare_models(
        baseline,
        optimized_results
    )

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    print("\n6. OPTIMIZED MODEL SUMMARY")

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
        optimized_results[columns]
        .round(6)
        .to_string(index=False)
    )

    # Save optimized evaluation results
    optimized_results.to_csv(
        MODELS_DIR
        / "optimized_evaluation_results.csv",
        index=False
    )

    # Save baseline comparison
    comparison.to_csv(
        MODELS_DIR
        / "model_comparison.csv",
        index=False
    )

    print("\n7. EVALUATION VALIDATION")

    for results in [item_results, user_results]:

        assert 0 <= results["precision_at_k"] <= 1

        assert 0 <= results["recall_at_k"] <= 1

        assert results["rmse"] >= 0

        assert results["mae"] >= 0

        assert 0 <= (
            results["recommendation_coverage"]
        ) <= 100

        assert 0 <= (
            results["prediction_coverage"]
        ) <= 100

    assert len(comparison) == 12

    print("Precision range: Passed")
    print("Recall range: Passed")
    print("RMSE validation: Passed")
    print("MAE validation: Passed")
    print("Coverage validation: Passed")
    print("Model comparison: Passed")

    print("\nOptimized evaluation results saved.")
    print("Baseline comparison saved.")

    print("\nOptimized model evaluation")
    print("completed successfully.")

    print("=" * 80)


if __name__ == "__main__":
    main()