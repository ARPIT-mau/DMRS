
"""FairFlix movie rating prediction interface."""

import numpy as np

from model_artifacts.load_models import load_pipeline


def predict_movie_ratings(ratings):
    """
    Predict ratings for movies using the existing hybrid model.

    Args:
        ratings: Dictionary {movie_id: rating}.

    Returns:
        List of predicted movie ratings.
    """

    pipeline = load_pipeline()

    if not isinstance(ratings, dict):
        raise TypeError("ratings must be a dictionary.")

    if any(
        not isinstance(value, (int, float)) or not 1 <= value <= 5
        for value in ratings.values()
    ):
        raise ValueError("Ratings must be between 1 and 5.")

    rating_vector = pipeline.vector_from_ratings(ratings)

    signals = pipeline.user_signals(rating_vector)

    user_mean = (
        float(np.mean(list(ratings.values())))
        if ratings else None
    )

    predicted_scores = pipeline.hybrid.predict_ratings(
        signals=signals,
        weights=pipeline.default_weights,
        user_mean=user_mean,
    )

    predictions = []

    for index, predicted_rating in enumerate(predicted_scores):

        movie_id = pipeline.item_id(index)

        # Skip movies already rated by the user.
        if rating_vector[index] > 0:
            continue

        movie = pipeline.movies.iloc[index]

        predictions.append({
            "movie_id": int(movie_id),
            "title": str(movie["title"]),
            "predicted_rating": round(float(predicted_rating), 2),
        })

    predictions.sort(
        key=lambda item: item["predicted_rating"],
        reverse=True,
    )

    return predictions


if __name__ == "__main__":

    sample_ratings = {
        1: 5,
        2: 4,
        3: 5,
    }

    results = predict_movie_ratings(sample_ratings)

    print("Top 10 predicted movie ratings:")

    for movie in results[:10]:
        print(
            f"{movie['title']} : "
            f"{movie['predicted_rating']}/5"
        )
