
"""Export trained FairFlix components into the model_artifacts directory."""

import json
from pathlib import Path

import joblib
import pandas as pd

from ml_engine import settings
from ml_engine.data_preprocessing.split import IdIndex, build_rating_matrix
from ml_engine.recommendation_pipeline import RecommendationPipeline


ROOT = settings.ROOT_DIR
ARTIFACTS = ROOT / "model_artifacts"
MODELS = ROOT / "models"
PROCESSED = ROOT / "data" / "processed"


def save_pickle(obj, filename):
    path = ARTIFACTS / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
    print(f"[SAVED] {path.relative_to(ROOT)}")


def main():
    pipeline_path = MODELS / "pipeline.joblib"
    evaluation_path = MODELS / "evaluation.json"
    train_path = PROCESSED / "train.csv"
    test_path = PROCESSED / "test.csv"

    # Check required files
    for path in (pipeline_path, train_path, test_path, evaluation_path):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading trained FairFlix pipeline...")

    pipeline = RecommendationPipeline.load(pipeline_path)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Reconstruct user mapping and training interaction matrix
    all_user_ids = pd.concat(
        [train["user_id"], test["user_id"]]
    ).unique()

    users = IdIndex.from_ids(all_user_ids)
    items = pipeline.items

    train_matrix = build_rating_matrix(train, users, items)

    # ------------------------------------------------
    # 1. TRAINED MODELS
    # ------------------------------------------------

    save_pickle(
        {
            "user_knn": pipeline.hybrid.user_knn,
            "item_knn": pipeline.hybrid.item_knn,
        },
        "trained_models/knn_model.pkl"
    )

    save_pickle(
        pipeline.hybrid.content.similarity,
        "trained_models/content_similarity.pkl"
    )

    save_pickle(
        pipeline.hybrid.content.genre_vectorizer,
        "trained_models/tfidf_vectorizer.pkl"
    )

    save_pickle(
        pipeline.hybrid,
        "trained_models/hybrid_model.pkl"
    )

    save_pickle(
        pipeline.hybrid.content.features,
        "trained_models/movie_features.pkl"
    )

    # ------------------------------------------------
    # 2. DATA ARTIFACTS
    # ------------------------------------------------

    save_pickle(
        train_matrix,
        "data/user_item_matrix.pkl"
    )

    save_pickle(
        {
            int(movie_id): int(index)
            for index, movie_id in enumerate(items.ids)
        },
        "data/movie_id_mapping.pkl"
    )

    save_pickle(
        {
            int(user_id): int(index)
            for index, user_id in enumerate(users.ids)
        },
        "data/user_id_mapping.pkl"
    )

    metadata = pipeline.movies.copy()

    if "genres" in metadata.columns:
        metadata["genres"] = metadata["genres"].apply(
            lambda value: "|".join(value)
            if isinstance(value, list) else str(value)
        )

    metadata.to_csv(
        ARTIFACTS / "data/movies_metadata.csv",
        index=False
    )

    print("[SAVED] data/movies_metadata.csv")

    # ------------------------------------------------
    # 3. EVALUATION ARTIFACTS
    # ------------------------------------------------

    report = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    evaluation_models = report.get("models", [])

    standard_models = [
        row for row in evaluation_models
        if row.get("key") in (
            "popularity", "content", "user_knn",
            "item_knn", "hybrid"
        )
    ]

    fairness_models = [
        row for row in evaluation_models
        if str(row.get("key", "")).startswith("fair_hybrid_")
    ]

    (ARTIFACTS / "evaluation/evaluation_metrics.json").write_text(
        json.dumps(
            {"meta": report.get("meta", {}),
             "models": standard_models},
            indent=4
        ),
        encoding="utf-8"
    )

    (ARTIFACTS / "evaluation/fairness_metrics.json").write_text(
        json.dumps(
            {"meta": report.get("meta", {}),
             "models": fairness_models},
            indent=4
        ),
        encoding="utf-8"
    )

    pd.DataFrame(evaluation_models).to_csv(
        ARTIFACTS / "evaluation/model_comparison.csv",
        index=False
    )

    training_report = [
        "FairFlix - Training and Evaluation Report",
        "=" * 48,
        f"Dataset: {report.get('meta', {}).get('dataset')}",
        f"Users: {len(users)}",
        f"Movies: {len(items)}",
        f"Training ratings: {train_matrix.nnz}",
        f"Testing ratings: {len(test)}",
        "",
        "Model Results:"
    ]

    for row in evaluation_models:
        training_report.append(
            f"{row.get('label', row.get('key'))}: "
            f"NDCG={row.get('ndcg@10')}, "
            f"Long-tail exposure={row.get('long_tail_exposure')}"
        )

    (ARTIFACTS / "evaluation/training_report.txt").write_text(
        "\n".join(training_report),
        encoding="utf-8"
    )

    print("[SAVED] Evaluation reports")

    # ------------------------------------------------
    # 4. CONFIGURATION
    # ------------------------------------------------

    config = {
        "artifact_version": pipeline.version,
        "dataset": report.get("meta", {}).get("dataset"),
        "n_users": len(users),
        "n_items": len(items),
        "n_train_ratings": int(train_matrix.nnz),
        "hybrid_weights": {
            "content": pipeline.default_weights.content,
            "user": pipeline.default_weights.user,
            "item": pipeline.default_weights.item,
        },
        "rerank_pool": pipeline.rerank_pool,
        "evaluation_k": report.get("meta", {}).get("k"),
    }

    (ARTIFACTS / "config/model_config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    print("[SAVED] config/model_config.json")

    print("\n===================================")
    print("FAIRFLIX ARTIFACT EXPORT COMPLETED")
    print("===================================")
    print(f"Artifacts directory: {ARTIFACTS}")


if __name__ == "__main__":
    main()
