import json
from pathlib import Path

import pytest

from backend.app import create_app
from ml_engine.evaluation.evaluator import evaluate

H = {"X-Requested-With": "FairFlix"}


@pytest.fixture(scope="module")
def app(tmp_path_factory, pipeline, dataset):
    root = tmp_path_factory.mktemp("api")
    pipeline.save(root / "pipeline.joblib")
    report = evaluate(pipeline, dataset["matrix"], dataset["test"], dataset["users"])
    (root / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
    return create_app({
        "TESTING": True, "DATABASE_PATH": root / "test.db", "MODEL_PATH": root / "pipeline.joblib",
        "EVALUATION_PATH": root / "evaluation.json", "SECRET_KEY": "test", "TMDB_API_KEY": "",
    })


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def signed_in(client):
    name = f"user_{id(client)}"
    res = client.post("/api/auth/register", json={"username": name, "email": f"{name}@example.com",
                                                  "password": "correct horse"}, headers=H)
    assert res.status_code == 201
    return client


def test_envelope_and_auth_flow(client):
    assert client.get("/api/auth/me").status_code == 401
    bad = client.post("/api/auth/register", json={"username": "x", "email": "bad", "password": "short"}, headers=H)
    assert bad.status_code == 400 and bad.json["success"] is False
    payload = {"username": "alice_w", "email": "alice@example.com", "password": "s3cret-pass"}
    assert client.post("/api/auth/register", json=payload, headers=H).status_code == 201
    assert client.post("/api/auth/register", json=payload, headers=H).status_code == 409
    assert client.get("/api/auth/me").json["data"]["username"] == "alice_w"
    client.post("/api/auth/logout", headers=H)
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/login", json={"identifier": "alice_w", "password": "nope-nope"},
                       headers=H).status_code == 401
    assert client.post("/api/auth/login", json={"identifier": "alice@example.com", "password": "s3cret-pass"},
                       headers=H).status_code == 200


def test_passwords_are_hashed(app):
    import sqlite3
    row = sqlite3.connect(app.config["DATABASE_PATH"]).execute("SELECT password_hash FROM users").fetchone()
    assert row and "s3cret-pass" not in row[0] and ":" in row[0]


def test_mutations_require_csrf_header(client):
    res = client.post("/api/auth/login", json={"identifier": "a", "password": "b"})
    assert res.status_code == 403


def test_browse_search_and_detail(client):
    res = client.get("/api/movies?per_page=5&sort=popularity")
    assert res.status_code == 200
    movies = res.json["data"]
    assert len(movies) == 5 and res.json["meta"]["total"] > 5
    counts = [m["rating_count"] for m in movies]
    assert counts == sorted(counts, reverse=True)
    one = client.get(f"/api/movies?q=film 7&per_page=3").json["data"]
    assert all("film 7" in m["title"].lower() for m in one)
    tail = client.get("/api/movies?group=long_tail&per_page=20").json["data"]
    assert tail and all(m["popularity_group"] == "long_tail" for m in tail)
    assert client.get("/api/movies?sort=bogus").status_code == 400
    assert client.get("/api/movies/999999").status_code == 404
    assert client.get(f"/api/movies/{movies[0]['id']}").json["data"]["id"] == movies[0]["id"]


def test_similar_movies(client):
    movie_id = client.get("/api/movies?per_page=1").json["data"][0]["id"]
    for method in ("content", "audience"):
        res = client.get(f"/api/movies/{movie_id}/similar?method={method}&k=5")
        assert res.status_code == 200 and len(res.json["data"]) == 5
        assert movie_id not in [m["id"] for m in res.json["data"]]
    assert client.get(f"/api/movies/{movie_id}/similar?method=x").status_code == 400


def test_user_data_requires_login(client):
    assert client.get("/api/me/watchlist").status_code == 401
    assert client.get("/api/recommendations").status_code == 401


def test_ratings_watchlist_preferences(signed_in):
    c = signed_in
    assert c.put("/api/me/ratings/1", json={"rating": 9}, headers=H).status_code == 400
    assert c.put("/api/me/ratings/1", json={"rating": 5}, headers=H).status_code == 200
    assert c.put("/api/me/ratings/1", json={"rating": 2}, headers=H).status_code == 200
    assert c.put("/api/me/ratings/424242", json={"rating": 2}, headers=H).status_code == 404
    assert c.get("/api/movies/1").json["data"]["user_rating"] == 2
    assert c.put("/api/me/watchlist/2", headers=H).status_code == 200
    assert [m["id"] for m in c.get("/api/me/watchlist").json["data"]] == [2]
    summary = c.get("/api/me/summary").json["data"]
    assert summary["rating_count"] == 1 and summary["watchlist_count"] == 1
    prefs = c.put("/api/me/preferences", json={"favourite_genres": ["Comedy"], "fairness_lambda": 0.3}, headers=H)
    assert prefs.json["data"] == {"favourite_genres": ["Comedy"], "fairness_lambda": 0.3}
    assert c.put("/api/me/preferences", json={"favourite_genres": ["Nope"]}, headers=H).status_code == 400
    assert c.delete("/api/me/ratings/1", headers=H).status_code == 200
    assert c.delete("/api/me/watchlist/2", headers=H).status_code == 200


def test_recommendations_cold_start_then_personalised(signed_in):
    c = signed_in
    cold = c.get("/api/recommendations?k=5").json["data"]
    assert cold["mode"] == "popularity_cold_start" and len(cold["items"]) == 5
    c.put("/api/me/preferences", json={"favourite_genres": ["Comedy"], "fairness_lambda": 0.2}, headers=H)
    assert c.get("/api/recommendations?k=5").json["data"]["mode"] == "genre_cold_start"
    for movie_id in range(1, 16):
        c.put(f"/api/me/ratings/{movie_id}", json={"rating": 5 if movie_id % 2 else 2}, headers=H)
    data = c.get("/api/recommendations?k=10&lambda=0.3").json["data"]
    assert data["mode"] == "personalised" and data["lambda"] == 0.3
    ids = [m["id"] for m in data["items"]]
    assert len(ids) == 10 and not set(ids) & set(range(1, 16))
    assert c.get("/api/recommendations?lambda=7").status_code == 400
    assert c.get("/api/recommendations?k=0").status_code == 400


def test_compare_lambda_zero_matches_and_fair_shifts(signed_in):
    c = signed_in
    for movie_id in range(1, 21):
        c.put(f"/api/me/ratings/{movie_id}", json={"rating": 4 + movie_id % 2}, headers=H)
    same = c.get("/api/recommendations/compare?lambda=0&k=10").json["data"]
    assert [m["id"] for m in same["conventional"]] == [m["id"] for m in same["fair"]]
    shifted = c.get("/api/recommendations/compare?lambda=0.5&k=10").json["data"]
    assert shifted["summary"]["fair"]["avg_popularity_score"] <= shifted["summary"]["conventional"]["avg_popularity_score"]
    assert all(m["conventional_rank"] >= 1 for m in shifted["fair"])


def test_fairness_results_endpoint(client):
    data = client.get("/api/fairness/results").json["data"]
    assert data["meta"]["dataset"] == "MovieLens 100K" and len(data["models"]) >= 9
    assert client.get("/api/fairness/config").json["data"]["lambdas"] == [0.0, 0.1, 0.2, 0.3, 0.5]


def test_frontend_pages_and_assets_are_served(client):
    import re
    pages = ["/", "/pages/login.html", "/pages/register.html", "/pages/dashboard.html", "/pages/discover.html",
             "/pages/recommendations.html", "/pages/movie.html", "/pages/fairness.html"]
    for page in pages:
        res = client.get(page)
        assert res.status_code == 200, page
        for ref in re.findall(r'(?:src|href)="(/[^"]+)"', res.get_data(as_text=True)):
            if ref.startswith("/pages/") or ref == "/":
                continue
            asset = client.get(ref)
            assert asset.status_code == 200, f"{page} -> {ref}"
    assert "javascript" in client.get("/js/ui.js").content_type


def test_frontend_and_unknown_api(client):
    assert client.get("/api/nope").status_code == 404
    assert client.get("/api/nope").json["success"] is False
