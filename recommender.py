import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity


def load_data(folder="data"):
    """Read the two CSV files into tables."""
    movies = pd.read_csv(f"{folder}/movies.csv")
    ratings = pd.read_csv(f"{folder}/ratings.csv")
    return movies, ratings


def preprocess(movies, ratings):
    """Clean the data and count every problem we fix."""
    report = {}
    report["movies_before"] = len(movies)
    report["ratings_before"] = len(ratings)

    # 1. Remove rows with missing values
    report["missing_movies"] = int(movies[["movieId", "title"]].isna().any(axis=1).sum())
    movies = movies.dropna(subset=["movieId", "title"])
    report["missing_ratings"] = int(ratings[["userId", "movieId", "rating"]].isna().any(axis=1).sum())
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])

    # 2. Remove duplicates
    report["duplicate_movies"] = int(movies.duplicated(subset=["movieId"]).sum())
    movies = movies.drop_duplicates(subset=["movieId"])
    report["duplicate_ratings"] = int(ratings.duplicated(subset=["userId", "movieId"]).sum())
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")

    # 3. Remove ratings outside the valid range 0.5 to 5.0
    valid = ratings["rating"].between(0.5, 5.0)
    report["invalid_ratings"] = int((~valid).sum())
    ratings = ratings[valid]

    # 4. Remove ratings that point to a movie not present in movies.csv
    known = ratings["movieId"].isin(movies["movieId"])
    report["unknown_movie_ratings"] = int((~known).sum())
    ratings = ratings[known]

    report["movies_after"] = len(movies)
    report["ratings_after"] = len(ratings)
    return movies.reset_index(drop=True), ratings.reset_index(drop=True), report


def build_matrix(movies, ratings, min_ratings=5):
    """Build the movie x user rating matrix (rows = movies, columns = users)."""
    # keep only movies that have enough ratings
    counts = ratings.groupby("movieId").size()
    keep = counts[counts >= min_ratings].index
    ratings = ratings[ratings["movieId"].isin(keep)]
    movies = movies[movies["movieId"].isin(keep)].reset_index(drop=True)

    # give every movie a row number and every user a column number
    movie_index = {movie_id: row for row, movie_id in enumerate(movies["movieId"])}
    users = np.sort(ratings["userId"].unique())
    user_index = {user_id: col for col, user_id in enumerate(users)}

    rows = ratings["movieId"].map(movie_index).to_numpy()
    cols = ratings["userId"].map(user_index).to_numpy()
    values = ratings["rating"].to_numpy()

    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(movies), len(users)))
    return movies, ratings, matrix, movie_index


def compute_similarity(matrix):
    """Cosine similarity between every pair of movies (row vs row)."""
    sim = cosine_similarity(matrix).astype(np.float32)
    np.fill_diagonal(sim, 0)  # a movie should never be recommended to itself
    return sim


def get_genres(movies):
    """List of all genres (used for the website dropdown)."""
    found = set()
    for g in movies["genres"].str.split("|"):
        found.update(g)
    found.discard("(no genres listed)")
    return sorted(found)


def find_movie(movies, query):
    """Find the row number of a movie from what the user typed."""
    q = query.strip().lower()
    titles = movies["title"].str.lower()

    exact = movies.index[titles == q]
    if len(exact) > 0:
        return int(exact[0])

    matches = movies.index[titles.str.contains(q, regex=False)]
    if len(matches) > 0:
        # if several movies match, take the one with the shortest title
        return int(min(matches, key=lambda i: len(movies.loc[i, "title"])))
    return None


def recommend(movie_name, genre, movies, sim, n=5):
    """Return the n most similar movies, optionally only from one genre."""
    row = find_movie(movies, movie_name)
    if row is None:
        return None, []

    scores = sim[row].copy()
    scores[row] = -1  # never recommend the selected movie itself

    if genre and genre != "Any genre":
        has_genre = movies["genres"].str.split("|").apply(lambda g: genre in g).to_numpy()
        scores[~has_genre] = -1  # remove movies from other genres

    best = np.argsort(-scores)[:n]
    results = []
    for i in best:
        if scores[i] <= 0:
            break
        results.append({
            "title": movies.loc[i, "title"],
            "genres": movies.loc[i, "genres"],
            "similarity": float(scores[i]),
        })
    return movies.loc[row, "title"], results


if __name__ == "__main__":
    movies, ratings = load_data()
    movies, ratings, report = preprocess(movies, ratings)
    for name, value in report.items():
        print(f"{name:25} {value}")

    movies, ratings, matrix, movie_index = build_matrix(movies, ratings)
    print()
    print("Matrix shape (movies x users):", matrix.shape)
    print("Filled cells:", matrix.nnz)
    density = 100 * matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    print(f"Density: {density:.2f}% of the cells have a rating")

    # Step 5 test: recommend 5 movies
    sim = compute_similarity(matrix)
    print()
    print("Genres:", get_genres(movies))

    for name, genre in [("Toy Story", "Any genre"), ("Titanic", "Comedy"), ("The Matrix", "Drama")]:
        picked, results = recommend(name, genre, movies, sim)
        print()
        print(f"Because you liked: {picked}   (genre: {genre})")
        for r in results:
            print(f"  {r['title']:50} {r['similarity']:.3f}   {r['genres']}")