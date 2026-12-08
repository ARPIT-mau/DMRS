
"""Load FairFlix trained pipeline and exported artifacts."""

from pathlib import Path
import joblib

from ml_engine.recommendation_pipeline import RecommendationPipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "pipeline.joblib"
ARTIFACT_DIR = ROOT_DIR / "model_artifacts"


def load_pipeline():
    """Load the original trained recommendation pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found: {MODEL_PATH}. "
            "Run python -m ml_engine.train first."
        )

    return RecommendationPipeline.load(MODEL_PATH)


def load_artifact(relative_path):
    """Load an individual exported artifact."""

    path = ARTIFACT_DIR / relative_path

    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {path}. "
            "Run python -m ml_engine.export_artifacts first."
        )

    return joblib.load(path)


def load_all_artifacts():
    """Load the exported model components."""

    return {
        "knn_model": load_artifact("trained_models/knn_model.pkl"),
        "content_similarity": load_artifact(
            "trained_models/content_similarity.pkl"
        ),
        "tfidf_vectorizer": load_artifact(
            "trained_models/tfidf_vectorizer.pkl"
        ),
        "hybrid_model": load_artifact(
            "trained_models/hybrid_model.pkl"
        ),
        "movie_features": load_artifact(
            "trained_models/movie_features.pkl"
        ),
        "user_item_matrix": load_artifact(
            "data/user_item_matrix.pkl"
        ),
        "movie_id_mapping": load_artifact(
            "data/movie_id_mapping.pkl"
        ),
        "user_id_mapping": load_artifact(
            "data/user_id_mapping.pkl"
        ),
    }


if __name__ == "__main__":
    pipeline = load_pipeline()
    artifacts = load_all_artifacts()

    print("FairFlix pipeline loaded successfully.")
    print(f"Movies available: {pipeline.n_items}")
    print(f"Artifacts loaded: {len(artifacts)}")
