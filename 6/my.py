import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Sample Ratings Data (or load from CSV)
ratings_data = pd.DataFrame({
    'user_id': [1, 1, 1, 2, 2, 3, 3, 4, 4, 4],
    'movie': ['Inception', 'Avatar', 'Titanic', 'Inception', 'Titanic', 'Avatar', 'Titanic', 'Inception', 'Avatar', 'Interstellar'],
    'rating': [5, 4, 3, 5, 4, 2, 5, 4, 5, 4]
})

# 2. Create User-Item Matrix
user_item_matrix = ratings_data.pivot_table(index='user_id', columns='movie', values='rating')
user_item_matrix.fillna(0, inplace=True)

# 3. Compute Similarity Between Movies (Item-Item)
movie_similarity = cosine_similarity(user_item_matrix.T)
movie_similarity_df = pd.DataFrame(movie_similarity, index=user_item_matrix.columns, columns=user_item_matrix.columns)

# 4. Function to Recommend Similar Movies
def recommend_movies(movie_name, n=3):
    if movie_name not in movie_similarity_df:
        return f"Movie '{movie_name}' not found."
    sim_scores = movie_similarity_df[movie_name].sort_values(ascending=False)
    return sim_scores.iloc[1:n+1]  # exclude the movie itself

# 5. Example Recommendation
print("Top 3 recommendations for 'Inception':\n")
print(recommend_movies('Inception', n=3))
