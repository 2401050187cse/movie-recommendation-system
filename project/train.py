import time
import shutil
import unittest

from project.config import (
    BASE_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR
)

from project.src.preprocessing import preprocess_data

from project.src.train_test_split import (
    save_train_test_data
)

from project.src.user_item_matrix import build_matrix

from project.src.item_based import train_item_model

from project.src.user_based import train_user_model

from project.src.popularity import PopularityRecommender

from project.src.evaluation import (
    main as evaluate_baseline
)

from project.src.optimized_evaluation import (
    main as evaluate_optimized
)


def print_heading(title):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def run_step(step_number, title, function):

    print_heading(
        f"STEP {step_number}: {title}"
    )

    start_time = time.perf_counter()

    function()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print(
        f"\n{title}: COMPLETED"
    )

    print(
        f"Execution time: {elapsed_time:.2f} seconds"
    )


def train_popularity_model():

    engine = PopularityRecommender()

    engine.save_model()

    print("\nTop 10 popular movies:")

    print(
        engine.recommend(top_k=10)
        .round(4)
        .to_string(index=False)
    )

    print("\nPopularity model saved successfully.")


def run_baseline_evaluation():

    evaluate_baseline()

    source = (
        MODELS_DIR
        / "evaluation_results.csv"
    )

    destination = (
        MODELS_DIR
        / "baseline_evaluation_results.csv"
    )

    shutil.copy2(
        source,
        destination
    )

    print(
        "\nBaseline evaluation results saved."
    )


def run_automated_tests():

    test_directory = (
        BASE_DIR
        / "project"
        / "tests"
    )

    loader = unittest.TestLoader()

    suite = loader.discover(
        start_dir=str(test_directory),
        pattern="test_*.py"
    )

    if suite.countTestCases() == 0:

        raise RuntimeError(
            "No automated tests discovered."
        )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    results = runner.run(suite)

    if not results.wasSuccessful():

        raise RuntimeError(
            "Automated testing failed."
        )

    print(
        "\nTotal Tests:",
        results.testsRun
    )

    print(
        "Failures:",
        len(results.failures)
    )

    print(
        "Errors:",
        len(results.errors)
    )

    print(
        "All automated tests passed."
    )


def verify_generated_files():

    required_processed_files = [

        "cleaned_movies.csv",

        "cleaned_ratings.csv",

        "train_ratings.csv",

        "test_ratings.csv",

        "user_item_matrix.npz",

        "user_mapping.json",

        "movie_mapping.json"
    ]

    required_model_files = [

        "item_similarity.npz",

        "user_similarity.npz",

        "popular_movies.csv",

        "evaluation_results.csv",

        "baseline_evaluation_results.csv",

        "optimized_evaluation_results.csv",

        "model_comparison.csv"
    ]

    print("\nPROCESSED DATA FILES")

    for filename in required_processed_files:

        file_path = (
            PROCESSED_DATA_DIR / filename
        )

        if not file_path.is_file():

            raise FileNotFoundError(file_path)

        if file_path.stat().st_size == 0:

            raise RuntimeError(
                f"Empty file: {file_path}"
            )

        print(f"[OK] {filename}")

    print("\nMODEL AND EVALUATION FILES")

    for filename in required_model_files:

        file_path = MODELS_DIR / filename

        if not file_path.is_file():

            raise FileNotFoundError(file_path)

        if file_path.stat().st_size == 0:

            raise RuntimeError(
                f"Empty file: {file_path}"
            )

        print(f"[OK] {filename}")

    print(
        "\nAll required files verified successfully."
    )


def main():

    pipeline_start = time.perf_counter()

    print_heading(
        "MOVIE RECOMMENDATION SYSTEM"
    )

    print("COMPLETE MACHINE LEARNING TRAINING PIPELINE")

    print("\nProject Directory:", BASE_DIR)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pipeline = [

        (
            "DATA PREPROCESSING",
            preprocess_data
        ),

        (
            "TRAIN-TEST SPLITTING",
            save_train_test_data
        ),

        (
            "SPARSE USER-ITEM MATRIX",
            build_matrix
        ),

        (
            "ITEM-BASED COLLABORATIVE FILTERING",
            train_item_model
        ),

        (
            "USER-BASED COLLABORATIVE FILTERING",
            train_user_model
        ),

        (
            "POPULARITY MODEL TRAINING",
            train_popularity_model
        ),

        (
            "BASELINE MODEL EVALUATION",
            run_baseline_evaluation
        ),

        (
            "OPTIMIZED MODEL EVALUATION",
            evaluate_optimized
        ),

        (
            "AUTOMATED TESTING",
            run_automated_tests
        ),

        (
            "GENERATED FILE VERIFICATION",
            verify_generated_files
        )
    ]

    try:

        for step_number, (title, function) in enumerate(
            pipeline,
            start=1
        ):

            run_step(
                step_number,
                title,
                function
            )

    except Exception as error:

        print_heading(
            "TRAINING PIPELINE FAILED"
        )

        print("Error:", error)

        raise

    total_time = (
        time.perf_counter() - pipeline_start
    )

    print_heading(
        "TRAINING PIPELINE COMPLETED SUCCESSFULLY"
    )

    print("Total Pipeline Steps:", len(pipeline))

    print("Completed Steps:", len(pipeline))

    print(
        f"Total Execution Time: {total_time:.2f} seconds"
    )

    print("\nAll datasets processed successfully.")

    print("All models trained successfully.")

    print("All evaluation reports generated.")

    print("All automated tests passed.")

    print("All required files verified.")

    print("\nPipeline Status: SUCCESS")

    print("=" * 80)


if __name__ == "__main__":

    main()