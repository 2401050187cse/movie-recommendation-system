from pathlib import Path
import pandas as pd

# Dataset directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Load datasets
movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("=" * 60)
print("MOVIE RECOMMENDATION SYSTEM")
print("DATASET EXPLORATION")
print("=" * 60)

# Movies dataset
print("\n1. MOVIES DATASET")
print(movies.head())

print("\nDataset Shape:", movies.shape)
print("Column Names:", movies.columns.tolist())

print("\nDataset Information:")
movies.info()

print("\nMissing Values:")
print(movies.isnull().sum())

print("\nDuplicate Records:", movies.duplicated().sum())

# Ratings dataset
print("\n2. RATINGS DATASET")
print(ratings.head())

print("\nDataset Shape:", ratings.shape)
print("Column Names:", ratings.columns.tolist())

print("\nDataset Information:")
ratings.info()

print("\nMissing Values:")
print(ratings.isnull().sum())

print("\nDuplicate Records:", ratings.duplicated().sum())

# Statistical analysis
print("\n3. RATING STATISTICS")
print(ratings["rating"].describe())

# Dataset summary
print("\n4. DATASET SUMMARY")

print("Total Movies:", movies["movieId"].nunique())
print("Total Users:", ratings["userId"].nunique())
print("Total Ratings:", len(ratings))
print("Rated Movies:", ratings["movieId"].nunique())
print("Average Rating:", round(ratings["rating"].mean(), 2))
print("Minimum Rating:", ratings["rating"].min())
print("Maximum Rating:", ratings["rating"].max())

# Rating distribution
print("\n5. RATING DISTRIBUTION")
print(ratings["rating"].value_counts().sort_index())

# Combine movies and ratings
merged_data = ratings.merge(movies, on="movieId", how="inner")

print("\n6. COMBINED MOVIE AND RATING DATA")
print(merged_data.head())

print("\nCombined Dataset Shape:", merged_data.shape)

print("\nDataset exploration completed successfully.")
print("=" * 60)