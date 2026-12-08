import json

from ml_engine.evaluation.evaluator import evaluate


def test_evaluation_report_is_complete_and_consistent(pipeline, dataset):
    report = evaluate(pipeline, dataset["matrix"], dataset["test"], dataset["users"], k=10)
    json.dumps(report)  # serialisable
    by_key = {m["key"]: m for m in report["models"]}
    assert {"popularity", "content", "user_knn", "item_knn", "hybrid"} <= set(by_key)
    for lam in (0.1, 0.2, 0.3, 0.5):
        assert f"fair_hybrid_{lam:g}" in by_key
    for model in report["models"]:
        for metric in ("precision@10", "recall@10", "f1@10", "ndcg@10", "intra_list_diversity",
                       "catalogue_coverage", "long_tail_exposure", "gini", "avg_popularity"):
            assert model[metric] is not None and model[metric] >= 0
        assert abs(sum(model["group_exposure"].values()) - 1) < 1e-9
    for key in ("popularity", "content", "user_knn", "item_knn", "hybrid"):
        assert by_key[key]["rmse"] >= by_key[key]["mae"] > 0
    # Fairness re-ranking must lower popularity concentration and raise long-tail share.
    assert by_key["fair_hybrid_0.5"]["avg_popularity"] < by_key["hybrid"]["avg_popularity"]
    assert by_key["fair_hybrid_0.5"]["long_tail_exposure"] >= by_key["hybrid"]["long_tail_exposure"]
    assert report["meta"]["users_evaluated"] > 0
