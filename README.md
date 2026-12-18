# Smart Movie Recommendation System Using Collaborative Filtering

Mini Project-I (BTD38101), B.Tech CSE (Data Science), Brainware University
Supervisor: Dr. Arnab Kundu

Type a movie you like, choose a genre, and get 5 similar movies.
The system uses **item-based collaborative filtering** with **cosine similarity**
on the MovieLens (ml-latest-small) dataset and is shown through a Flask web page.

## Results (603 users, K = 5, relevant = rating >= 4)

| Method | Precision@5 | Recall@5 | HitRate@5 |
|---|---|---|---|
| Item-based CF | 0.213 | 0.116 | 0.582 |
| Popularity | 0.140 | 0.058 | 0.428 |
| Random | 0.003 | 0.001 | 0.013 |

## Project structure

```
movie_recommender/
├── data/
│   ├── movies.csv        MovieLens movies
│   └── ratings.csv       MovieLens ratings
├── templates/index.html  web page
├── static/style.css      styling
├── recommender.py        load, clean, matrix, similarity, recommend()
├── app.py                Flask web app
├── evaluate.py           Precision / Recall / HitRate vs baselines
└── explore.py            first look at the data
```

## Setup (Windows, PowerShell)

1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH").
2. Open the project folder in a terminal and install the libraries:

```
python -m pip install flask pandas numpy scipy scikit-learn
```

3. Download **ml-latest-small** from https://grouplens.org/datasets/movielens/latest/
   and put `movies.csv` and `ratings.csv` inside the `data` folder.

## Run the website

```
python app.py
```

Open http://127.0.0.1:5000 in Chrome or Edge, type a movie (for example `Toy Story`),
pick a genre and click **Recommend**. Press Ctrl + C in the terminal to stop.

## Check the data pipeline

```
python recommender.py
```

Prints the cleaning report (duplicates and invalid rows removed), the matrix size and
density, the genre list and sample recommendations.

## Run the evaluation

```
python evaluate.py
```

Takes about a minute. Each user's ratings are split 80/20; the model is built on the
80% and compared with a popularity baseline and a random baseline.

## How it works

1. Load and clean the data (missing values, duplicates, invalid ratings).
2. Drop movies with fewer than 5 ratings.
3. Build a sparse movie x user rating matrix.
4. Compute cosine similarity between all movie pairs.
5. For the chosen movie: keep the chosen genre, remove the movie itself, return the top 5.

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip` is not recognized | Use `python -m pip install ...` |
| `FileNotFoundError: data/movies.csv` | Put the two CSV files inside the `data` folder |
| Nothing is printed when running a file | Check the last two lines: `if __name__ == "__main__":` then `main()` |
| Page looks stretched or unstyled | Check `static/style.css` for typos, press Ctrl + 0 then Ctrl + F5 |
| "Movie not found" | Try part of the title, e.g. `matrix` |

## Limitations

- MovieLens is mostly Western films; Hindi and Bengali movies are not covered.
- New movies or users with too few ratings cannot be handled (cold start).
- Raw cosine similarity favours popular movies.

## Credits

Dataset: F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context",
ACM TiiS 5(4), 2015. https://grouplens.org/datasets/movielens/
