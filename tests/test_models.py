import numpy as np
import pytest

from ml_engine.debiasing.reranker import fairness_rerank, rank_candidates
from ml_engine.evaluation import metrics
from ml_engine.hybrid.hybrid_model import HybridWeights, min_max


@pytest.fixture(scope="module")
def user_vector(pipeline, dataset):
    return dataset["matrix"].getrow(0).toarray().ravel()


def test_content_similar_movies(pipeline):
    similar = pipeline.similar_items(5, 8, "content")
    assert 5 not in [i for i, _ in similar]
    scores = [s for _, s in similar]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 1.0001 for s in scores)


def test_audience_similar_movies(pipeline):
    similar = pipeline.similar_items(int(np.argmax(pipeline.popularity.counts)), 5, "audience")
    assert len(similar) == 5


def test_collaborative_models_predict_ratings(pipeline, user_vector):
    signals = pipeline.user_signals(user_vector, exclude_user=0)
    for preds in signals.preds[1:]:
        finite = preds[~np.isnan(preds)]
        assert finite.size > 0
        assert finite.min() >= 0.5 and finite.max() <= 5.5


def test_user_knn_excludes_self(pipeline, user_vector):
    sims = pipeline.hybrid.user_knn.user_similarities(user_vector, exclude_user=0)
    assert sims[0] == 0
    assert (sims >= 0).all()


def test_recommendations_exclude_rated_items(pipeline, user_vector):
    recs = pipeline.recommend(user_vector, k=10, lam=0.0, exclude_user=0)
    assert len(recs) == 10
    assert all(user_vector[r.item_index] == 0 for r in recs)
    scores = [r.hybrid_score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= s <= 1 for s in scores)


def test_new_user_falls_back_to_popularity(pipeline):
    recs = pipeline.recommend(np.zeros(pipeline.n_items), k=5, lam=0.0)
    counts = pipeline.popularity.counts
    assert [r.item_index for r in recs] == list(np.argsort(-counts, kind="stable")[:5])


def test_new_user_with_genres_uses_content(pipeline):
    recs = pipeline.recommend(np.zeros(pipeline.n_items), k=10, lam=0.0, genres=["Comedy"])
    assert len(recs) == 10
    assert any("Comedy" in pipeline.movies.loc[r.item_index, "genres"] for r in recs)


def test_unseen_movie_is_scored_via_content(pipeline, user_vector):
    unseen = np.flatnonzero(pipeline.popularity.counts == 0)
    if unseen.size == 0:
        pytest.skip("every synthetic movie has training ratings")
    signals = pipeline.user_signals(user_vector, exclude_user=0)
    weights = pipeline.hybrid._effective_weights(pipeline.default_weights, signals.n_ratings)
    assert np.allclose(weights[:, unseen[0]], [1, 0, 0])


def test_weights_validation_and_normalisation():
    with pytest.raises(ValueError):
        HybridWeights(0, 0, 0)
    with pytest.raises(ValueError):
        HybridWeights(-1, 1, 1)
    out = min_max(np.array([5.0, 1.0, 3.0, 99.0]), np.array([True, True, True, False]))
    assert out.tolist() == [1.0, 0.0, 0.5, 0.0]


def test_lambda_zero_reproduces_original_ranking(pipeline, user_vector):
    signals = pipeline.user_signals(user_vector, exclude_user=0)
    mask = user_vector <= 0
    hybrid = pipeline.hybrid.hybrid_scores(signals, mask, pipeline.default_weights)
    original = rank_candidates(hybrid, mask)[:20]
    top, _ = fairness_rerank(hybrid, pipeline.popularity.normalized, mask, 0.0, 20, 100)
    np.testing.assert_array_equal(top, original)


def test_reranking_lowers_popularity_and_stays_in_pool(pipeline, user_vector):
    signals = pipeline.user_signals(user_vector, exclude_user=0)
    mask = user_vector <= 0
    hybrid = pipeline.hybrid.hybrid_scores(signals, mask, pipeline.default_weights)
    pop = pipeline.popularity.normalized
    pool = set(rank_candidates(hybrid, mask)[:50].tolist())
    previous = None
    for lam in (0.0, 0.1, 0.2, 0.3, 0.5):
        top, fair = fairness_rerank(hybrid, pop, mask, lam, 10, 50)
        assert set(top.tolist()) <= pool
        assert (np.diff(fair) <= 1e-12).all()
        mean_pop = pop[top].mean()
        if previous is not None:
            assert mean_pop <= previous + 1e-9
        previous = mean_pop


def test_negative_lambda_rejected(pipeline):
    with pytest.raises(ValueError):
        fairness_rerank(np.ones(3), np.ones(3), np.ones(3, bool), -0.1, 2, 10)


def test_metrics_known_values():
    rec = np.array([1, 2, 3, 4])
    assert metrics.precision_at_k(rec, {1, 3, 9}, 4) == 0.5
    assert metrics.recall_at_k(rec, {1, 3, 9}, 4) == pytest.approx(2 / 3)
    assert metrics.f1_at_k(0.5, 2 / 3) == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert metrics.ndcg_at_k(np.array([1, 2]), {1, 2}, 2) == pytest.approx(1.0)
    assert metrics.ndcg_at_k(np.array([9, 1]), {1}, 2) == pytest.approx(1 / np.log2(3))
    assert metrics.rmse(np.array([3.0, -4.0])) == pytest.approx(np.sqrt(12.5))
    assert metrics.mae(np.array([3.0, -4.0])) == 3.5
    assert metrics.gini(np.array([5, 5, 5, 5])) == pytest.approx(0)
    assert metrics.gini(np.array([0, 0, 0, 10])) == pytest.approx(0.75)
    sim = np.array([[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]])
    assert metrics.intra_list_diversity(np.array([0, 1]), sim) == pytest.approx(0.5)
