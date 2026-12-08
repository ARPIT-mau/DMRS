
"""FairFlix recommendation interface."""

from ml_engine.hybrid.hybrid_model import HybridWeights

from model_artifacts.load_models import load_pipeline


def get_recommendations(
    ratings,
    k=10,
    fairness_lambda=0.2,
    genres=None,
    weights=None,
):
    """
    Generate personalized fairness-aware movie recommendations.

    Args:
        ratings: Dictionary {movie_id: rating}, ratings from 1 to 5.
        k: Number of recommendations.
        fairness_lambda: Fairness penalty.
        genres: Optional list of preferred genres.
        weights: Optional dictionary of hybrid weights.

    Returns:
        List of recommendation dictionaries.
    """

    pipeline = load_pipeline()

    if not isinstance(ratings, dict):
        raise TypeError("ratings must be a dictionary.")

    if any(
        not isinstance(value, (int, float)) or not 1 <= value <= 5
        for value in ratings.values()
    ):
        raise ValueError("Ratings must be between 1 and 5.")

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    if not 0 <= fairness_lambda:
        raise ValueError("fairness_lambda must be non-negative.")

    rating_vector = pipeline.vector_from_ratings(ratings)

    hybrid_weights = (
        HybridWeights.from_dict(weights)
        if weights is not None
        else pipeline.default_weights
    )

    results = pipeline.recommend(
        ratings=rating_vector,
        k=k,
        lam=fairness_lambda,
        weights=hybrid_weights,
        genres=genres,
    )

    recommendations = []

    for result in results:
        movie = pipeline.movies.iloc[result.item_index]

        recommendations.append({
            "movie_id": int(pipeline.item_id(result.item_index)),
            "title": str(movie["title"]),
            "hybrid_score": float(result.hybrid_score),
            "fair_score": float(result.fair_score),
            "conventional_rank": int(result.conventional_rank),
            "components": result.components,
        })

    return recommendations


if __name__ == "__main__":
    sample_ratings = {
        1: 5,
        2: 4,
        3: 5,
        4: 3,
    }

    results = get_recommendations(
        ratings=sample_ratings,
        k=10,
        fairness_lambda=0.2,
    )

    for index, movie in enumerate(results, start=1):
        print(
            f"{index}. {movie['title']} "
            f"| Fair score: {movie['fair_score']:.4f}"
        )
