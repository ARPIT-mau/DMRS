import numpy as np
import pandas as pd

from ml_engine.data_preprocessing import loader
from ml_engine.data_preprocessing.split import split_ratings


def test_movies_are_cleaned(dataset):
    movies = dataset["movies"]
    assert movies["year"].notna().all()
    missing_date = movies[movies["item_id"] == 4].iloc[0]  # no release date: year comes from the title
    assert missing_date["year"] == 1973 and not missing_date["year_imputed"]
    assert movies["genres"].map(len).min() >= 1  # genre-less movie becomes "unknown"
    assert movies.loc[movies["item_id"] == 1, "title"].item() == "The Film 1"
    assert movies["genre_text"].str.contains("decade_").all()


def test_ratings_unique_and_valid(dataset):
    ratings = dataset["ratings"]
    assert not ratings.duplicated(["user_id", "item_id"]).any()
    assert ratings["rating"].between(1, 5).all()


def test_split_is_reproducible_and_disjoint(dataset):
    ratings = dataset["ratings"]
    a_train, a_test = split_ratings(ratings, 0.2, 42)
    b_train, b_test = split_ratings(ratings.sample(frac=1, random_state=1), 0.2, 42)
    pd.testing.assert_frame_equal(a_test, b_test)
    keys = lambda df: set(zip(df.user_id, df.item_id))
    assert not keys(a_train) & keys(a_test)
    assert len(a_train) + len(a_test) == len(ratings)
    assert a_train.groupby("user_id").size().min() >= 1
    assert a_test.groupby("user_id").size().min() >= 1


def test_rating_matrix_matches_train(dataset):
    matrix, train = dataset["matrix"], dataset["train"]
    assert matrix.nnz == len(train)
    row = train.iloc[0]
    assert matrix[dataset["users"].to_index([row.user_id])[0],
                  dataset["items"].to_index([row.item_id])[0]] == row.rating


def test_popularity_uses_training_data_only(pipeline, dataset):
    expected = np.asarray(dataset["matrix"].getnnz(axis=0)).ravel()
    np.testing.assert_array_equal(pipeline.popularity.counts, expected)
