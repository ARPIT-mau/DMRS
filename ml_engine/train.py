"""Train, persist and evaluate the recommender:  python -m ml_engine.train"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ml_engine import settings
from ml_engine.data_preprocessing import loader
from ml_engine.data_preprocessing.split import IdIndex, build_rating_matrix, split_ratings
from ml_engine.evaluation.evaluator import evaluate
from ml_engine.recommendation_pipeline import RecommendationPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FairFlix models on MovieLens 100K")
    parser.add_argument("--data-dir", default=None, help="Directory containing u.data and u.item")
    parser.add_argument("--models-dir", default=str(settings.MODELS_DIR))
    parser.add_argument("--processed-dir", default=str(settings.PROCESSED_DIR))
    parser.add_argument("--k", type=int, default=settings.EVAL_K)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    started = time.time()
    directory = loader.dataset_dir() if args.data_dir is None else Path(args.data_dir)
    if not (directory / "u.data").exists():
        print("Dataset not found, downloading MovieLens 100K ...")
        directory = loader.download_dataset()

    ratings = loader.load_ratings(directory)
    movies = loader.load_movies(directory)
    train, test = split_ratings(ratings, settings.TEST_RATIO, settings.RANDOM_SEED)
    loader.save_processed(movies, train, test, Path(args.processed_dir))
    users = IdIndex.from_ids(ratings["user_id"])
    items = IdIndex.from_ids(movies["item_id"])
    train_matrix = build_rating_matrix(train, users, items)
    print(f"{len(users)} users, {len(items)} movies, {len(train)} train / {len(test)} test ratings")

    meta = {"seed": settings.RANDOM_SEED, "test_ratio": settings.TEST_RATIO,
            "n_train_ratings": len(train), "n_test_ratings": len(test)}
    pipeline = RecommendationPipeline.train(train_matrix, movies, items, meta=meta)
    models_dir = Path(args.models_dir)
    pipeline.save(models_dir / "pipeline.joblib")
    print(f"Saved pipeline to {models_dir / 'pipeline.joblib'}")

    if not args.skip_eval:
        report = evaluate(pipeline, train_matrix, test, users, k=args.k,
                          progress=lambda i, n: print(f"evaluated {i}/{n} users", flush=True) if i % 200 == 0 else None)
        print()
        (models_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for row in report["models"]:
            print(f"{row['key']:<18} ndcg={row[f'ndcg@{args.k}']:.4f} gini={row['gini']:.3f} "
                  f"long_tail={row['long_tail_exposure']:.3f} coverage={row['catalogue_coverage']:.3f}")
    print(f"Done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
