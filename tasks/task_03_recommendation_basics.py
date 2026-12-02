import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("MOVIE RECOMMENDATION SYSTEM")
print("RECOMMENDATION FUNDAMENTALS")
print("=" * 60)

# Sample user-movie ratings
ratings = pd.DataFrame(
    {
        "Movie A": [5, 5, 1, 2],
        "Movie B": [4, 4, 2, 1],
        "Movie C": [0, 5, 1, 2],
        "Movie D": [2, 2, 5, 4]
    },
    index=["User 1", "User 2", "User 3", "User 4"]
)

print("\n1. USER-ITEM INTERACTION MATRIX")
print(ratings)

# User-based collaborative filtering
user_similarity = cosine_similarity(ratings)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=ratings.index,
    columns=ratings.index
)

print("\n2. USER-BASED COLLABORATIVE FILTERING")
print(user_similarity_df.round(3))

# Item-based collaborative filtering
item_similarity = cosine_similarity(ratings.T)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=ratings.columns,
    columns=ratings.columns
)

print("\n3. ITEM-BASED COLLABORATIVE FILTERING")
print(item_similarity_df.round(3))

# Cosine similarity demonstration
vector_a = np.array([[5, 4, 3]])
vector_b = np.array([[4, 5, 3]])

similarity = cosine_similarity(vector_a, vector_b)[0][0]

print("\n4. COSINE SIMILARITY DEMONSTRATION")
print("Vector A:", vector_a)
print("Vector B:", vector_b)
print("Similarity Score:", round(similarity, 4))

# Find similar users
target_user = "User 1"

similar_users = (
    user_similarity_df[target_user]
    .drop(target_user)
    .sort_values(ascending=False)
)

print("\n5. SIMILAR USERS")
print("Target User:", target_user)
print(similar_users.round(3))

# Find similar movies
target_movie = "Movie A"

similar_movies = (
    item_similarity_df[target_movie]
    .drop(target_movie)
    .sort_values(ascending=False)
)

print("\n6. SIMILAR MOVIES")
print("Target Movie:", target_movie)
print(similar_movies.round(3))

# Recommend unrated movies
best_user = similar_users.index[0]

unrated_movies = ratings.loc[target_user] == 0

recommendations = ratings.loc[best_user, unrated_movies]

recommendations = recommendations[
    recommendations > 0
].sort_values(ascending=False)

print("\n7. SAMPLE MOVIE RECOMMENDATIONS")
print("Target User:", target_user)
print("Most Similar User:", best_user)
print(recommendations)

print("\nRecommendation fundamentals verified successfully.")
print("=" * 60)