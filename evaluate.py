import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from recommender import load_data, preprocess

K = 5        # we recommend 5 movies
LIKE = 4.0   # a rating of 4 or more means "the user liked it"
SEED = 42    # makes the random split the same every time


def split_per_user(ratings, test_frac=0.2, seed=SEED):
    """For every user, hide 20% of their ratings (test) and keep 80% (train)."""
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for user, grp in ratings.groupby("userId"):
        if len(grp) < 5:
            train_parts.append(grp)
            continue
        order = rng.permutation(len(grp))
        n_test = max(1, int(len(grp) * test_frac))
        test_parts.append(grp.iloc[order[:n_test]])
        train_parts.append(grp.iloc[order[n_test:]])
    return pd.concat(train_parts), pd.concat(test_parts)


def main():
    movies, ratings = load_data()
    movies, ratings, report = preprocess(movies, ratings)

    train, test = split_per_user(ratings)

    # Build the movie x user matrix from TRAIN data only
    movie_ids = np.sort(ratings["movieId"].unique())
    movie_pos = {m: i for i, m in enumerate(movie_ids)}
    user_ids = np.sort(ratings["userId"].unique())
    user_pos = {u: i for i, u in enumerate(user_ids)}

    rows = train["movieId"].map(movie_pos).values
    cols = train["userId"].map(user_pos).values
    matrix = sparse.csr_matrix(
        (train["rating"].values, (rows, cols)),
        shape=(len(movie_ids), len(user_ids)),
    )

    sim = cosine_similarity(matrix).astype(np.float32)
    np.fill_diagonal(sim, 0)

    popularity = np.asarray((matrix > 0).sum(axis=1)).ravel()

    train_by_user = {u: g for u, g in train.groupby("userId")}
    test_by_user = {u: g for u, g in test.groupby("userId")}

    rng = np.random.default_rng(SEED)
    scores = {"Item-based CF": [], "Popularity": [], "Random":[]}
    used = 0

    for user, test_grp in test_by_user.items():
        relevant = set(test_grp[test_grp["rating"] >= LIKE]["movieId"])
        if not relevant or user not in train_by_user:
            continue
        tr = train_by_user[user]
        liked = tr[tr["rating"] >= LIKE]["movieId"].map(movie_pos).values
        if len(liked) == 0:
            continue
        seen = tr["movieId"].map(movie_pos).values

        cf = sim[liked].sum(axis=0)
        pop = popularity.astype(float)
        rnd = rng.random(len(movie_ids))

        for name, s in [("Item-based CF", cf), ("Popularity", pop), ("Random", rnd)]:
            s = s.copy()
            s[seen] = -np.inf   # never recommend what the user already rated
            top = np.argsort(-s)[:K]
            recs = set(movie_ids[top])
            hits = len(recs & relevant)
            scores[name].append((hits / K, hits / len(relevant), 1.0 if hits > 0 else 0.0))
        used += 1

    print(f"\nUsers evaluated: {used}\n")
    print(f"{'Method':<16}{'Precision@5':>13}{'Recall@5':>11}{'HitRate@5':>12}")
    print("-" * 52)
    for name, vals in scores.items():
        p, r, h = np.mean(vals, axis=0)
        print(f"{name:<16}{p:>13.3f}{r:>11.3f}{h:>12.3f}") 


if __name__ == "__main__":
    main()