from flask import Flask, jsonify, render_template, request

from recommender import (
    load_data, preprocess, build_matrix, compute_similarity, get_genres, recommend,
)

app = Flask(__name__)

# Build the model ONCE, when the website starts
movies, ratings = load_data()
movies, ratings, report = preprocess(movies, ratings)
movies, ratings, matrix, movie_index = build_matrix(movies, ratings)
sim = compute_similarity(matrix)
genres = get_genres(movies)


@app.route("/")
def home():
    """Show the web page."""
    return render_template("index.html", genres=genres)


@app.route("/api/recommend")
def api_recommend():
    """Return the 5 recommendations as JSON."""
    movie = request.args.get("movie", "").strip()
    genre = request.args.get("genre", "Any genre")

    if not movie:
        return jsonify({"error": "Please type a movie name."}), 400

    picked, results = recommend(movie, genre, movies, sim)
    if picked is None:
        return jsonify({"error": "Movie not found. Try another title."}), 404
    return jsonify({"picked": picked, "results": results})


if __name__ == "__main__":
    app.run(debug=True)