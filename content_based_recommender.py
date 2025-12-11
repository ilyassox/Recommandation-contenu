"""
Content-Based Movie Recommender System
======================================

This script implements a content-based recommender system using movie genres
and cosine similarity. It recommends the top 10 unseen movies for a given user
based on their genre preferences derived from movies they have rated >= 3.5.

Dataset: MovieLens "ml-latest-small" (movies.csv, ratings.csv, tags.csv, links.csv)
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sys
from typing import Tuple, List, Optional


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(
    movies_path: str = "data/movies.csv",
    ratings_path: str = "data/ratings.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load movies and ratings CSV files.
    
    Args:
        movies_path: Path to movies.csv file.
        ratings_path: Path to ratings.csv file.
    
    Returns:
        Tuple of (movies_df, ratings_df).
    
    Raises:
        FileNotFoundError: If either CSV file is not found.
    """
    try:
        movies_df = pd.read_csv(movies_path)
        ratings_df = pd.read_csv(ratings_path)
        print(f"✓ Loaded {len(movies_df)} movies and {len(ratings_df)} ratings")
        return movies_df, ratings_df
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)


# ============================================================================
# GENRE FEATURE ENGINEERING
# ============================================================================

def prepare_genre_features(movies_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Transform movie genres into binary feature vectors.
    
    Each movie gets a binary column for each unique genre (1 if present, 0 otherwise).
    
    Args:
        movies_df: DataFrame with columns [movieId, title, genres].
                   Genres are pipe-separated strings (e.g., "Adventure|Comedy|Fantasy").
    
    Returns:
        Tuple of:
        - movies_df_with_genres: Original DataFrame with added binary genre columns.
        - genre_columns: List of genre names (column names).
    
    Example:
        Input genres column: "Adventure|Comedy|Fantasy"
        Output: Columns 'Adventure'=1, 'Comedy'=1, 'Fantasy'=1, other genres=0.
    """
    # Get all unique genres
    all_genres = set()
    for genres_str in movies_df['genres']:
        if pd.notna(genres_str):
            all_genres.update(genres_str.split('|'))
    
    # Remove '(no genres listed)' if present
    all_genres.discard('(no genres listed)')
    genre_list = sorted(list(all_genres))
    
    # Create binary columns for each genre
    for genre in genre_list:
        movies_df[genre] = movies_df['genres'].apply(
            lambda x: 1 if pd.notna(x) and genre in x.split('|') else 0
        )
    
    print(f"✓ Created {len(genre_list)} genre feature columns")
    print(f"  Genres: {', '.join(genre_list[:10])}{'...' if len(genre_list) > 10 else ''}")
    
    return movies_df, genre_list


# ============================================================================
# USER PROFILE BUILDING
# ============================================================================

def build_user_profile(
    user_id: int,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    genre_columns: List[str],
    like_threshold: float = 3.5
) -> Optional[np.ndarray]:
    """
    Build a user profile as the average genre vector of liked movies.
    
    A movie is considered "liked" if the user rated it >= like_threshold.
    
    Args:
        user_id: The ID of the user.
        ratings_df: DataFrame with columns [userId, movieId, rating, timestamp].
        movies_df: DataFrame with genre binary columns (from prepare_genre_features).
        genre_columns: List of genre column names.
        like_threshold: Minimum rating to consider a movie as "liked" (default: 3.5).
    
    Returns:
        User profile as a 1D numpy array of shape (num_genres,).
        Returns None if the user has no liked movies.
    """
    # Get movies rated by this user
    user_ratings = ratings_df[ratings_df['userId'] == user_id]
    
    if len(user_ratings) == 0:
        return None
    
    # Filter liked movies (rating >= threshold)
    liked_movies = user_ratings[user_ratings['rating'] >= like_threshold]
    
    if len(liked_movies) == 0:
        return None
    
    # Get the genre vectors for liked movies
    liked_movie_ids = liked_movies['movieId'].values
    liked_movies_df = movies_df[movies_df['movieId'].isin(liked_movie_ids)]
    
    # Compute user profile as the mean of genre vectors
    genre_vectors = liked_movies_df[genre_columns].values
    user_profile = np.mean(genre_vectors, axis=0)
    
    return user_profile


# ============================================================================
# RECOMMENDATION ENGINE
# ============================================================================

def recommend_movies(
    user_id: int,
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    genre_columns: List[str],
    top_n: int = 10,
    like_threshold: float = 3.5
) -> pd.DataFrame:
    """
    Recommend the top N unseen movies for a user based on cosine similarity.
    
    Algorithm:
    1. Build a user profile from movies they liked (rating >= like_threshold).
    2. Compute cosine similarity between user profile and all movies.
    3. Filter out movies the user has already rated.
    4. Return top N recommendations sorted by similarity score (descending).
    
    Args:
        user_id: The ID of the user.
        movies_df: DataFrame with genre binary columns.
        ratings_df: DataFrame with ratings.
        genre_columns: List of genre column names.
        top_n: Number of recommendations to return (default: 10).
        like_threshold: Minimum rating for "liked" movies (default: 3.5).
    
    Returns:
        DataFrame with columns ["movieId", "title", "score"]
        sorted by "score" in descending order, limited to top_n rows.
    """
    # Build user profile
    user_profile = build_user_profile(
        user_id, ratings_df, movies_df, genre_columns, like_threshold
    )
    
    if user_profile is None:
        print(f"  User {user_id} has no liked movies (rating >= {like_threshold})")
        return pd.DataFrame(columns=["movieId", "title", "score"])
    
    # Get movies already seen by the user
    seen_movie_ids = set(ratings_df[ratings_df['userId'] == user_id]['movieId'].values)
    
    # Compute cosine similarity
    movie_genre_vectors = movies_df[genre_columns].values
    similarities = cosine_similarity([user_profile], movie_genre_vectors)[0]
    
    # Add similarity scores to movies dataframe
    movies_df_copy = movies_df.copy()
    movies_df_copy['score'] = similarities
    
    # Filter out seen movies
    unseen_movies = movies_df_copy[~movies_df_copy['movieId'].isin(seen_movie_ids)]
    
    # Sort by score (descending) and get top N
    recommendations = unseen_movies[['movieId', 'title', 'score']].nlargest(top_n, 'score')
    
    return recommendations.reset_index(drop=True)


# ============================================================================
# USER PREFERENCE ANALYSIS
# ============================================================================

def analyze_user_preferences(
    user_id: int,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    genre_columns: List[str],
    like_threshold: float = 3.5,
    top_genres: int = 5
) -> None:
    """
    Display the user's top preferred genres based on their profile.
    
    Args:
        user_id: The ID of the user.
        ratings_df: DataFrame with ratings.
        movies_df: DataFrame with genre binary columns.
        genre_columns: List of genre column names.
        like_threshold: Minimum rating for "liked" movies.
        top_genres: Number of top genres to display.
    """
    user_profile = build_user_profile(
        user_id, ratings_df, movies_df, genre_columns, like_threshold
    )
    
    if user_profile is None:
        print(f"  Cannot analyze user {user_id}: no liked movies found.")
        return
    
    # Create a series of genre weights
    genre_weights = pd.Series(user_profile, index=genre_columns).sort_values(ascending=False)
    
    print(f"\n  User {user_id} top preferred genres:")
    for i, (genre, weight) in enumerate(genre_weights.head(top_genres).items(), 1):
        print(f"    {i}. {genre:20s} (weight: {weight:.3f})")


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main() -> None:
    """
    Main entry point: load data, prepare features, and generate recommendations.
    """
    print("=" * 70)
    print("Content-Based Movie Recommender System")
    print("=" * 70)
    print()
    
    # Load data
    movies_df, ratings_df = load_data()
    print()
    
    # Prepare genre features
    movies_df, genre_columns = prepare_genre_features(movies_df)
    print()
    
    # Get user input
    try:
        user_input = input("Enter userId (or press Enter for default userId=1): ").strip()
        user_id = int(user_input) if user_input else 1
    except ValueError:
        print("Invalid input. Using default userId=1.")
        user_id = 1
    
    print()
    
    # Check if user exists in the dataset
    if user_id not in ratings_df['userId'].values:
        print(f"Error: User {user_id} not found in the dataset.")
        print(f"  Valid userId range: {ratings_df['userId'].min()} - {ratings_df['userId'].max()}")
        return
    
    # Generate recommendations
    print(f"Generating recommendations for user {user_id}...")
    recommendations = recommend_movies(
        user_id, movies_df, ratings_df, genre_columns, top_n=10, like_threshold=3.5
    )
    
    print()
    
    if len(recommendations) == 0:
        print(f"No recommendations available for user {user_id}.")
        return
    
    # Display recommendations
    print(f"Top 10 content-based recommendations for user {user_id}")
    print("-" * 70)
    print(f"{'Rank':<6} {'Title':<45} {'Score':>10}")
    print("-" * 70)
    
    for idx, row in recommendations.iterrows():
        rank = idx + 1
        title = row['title'][:42] + "..." if len(row['title']) > 45 else row['title']
        score = row['score']
        print(f"{rank:<6} {title:<45} {score:>10.3f}")
    
    print("-" * 70)
    print()
    
    # Display user preferences
    analyze_user_preferences(user_id, ratings_df, movies_df, genre_columns)
    
    print()
    print("=" * 70)


# ============================================================================
# SCRIPT ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
