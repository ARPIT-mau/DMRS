from flask import Blueprint

from backend.controllers import auth_controller, movie_controller, recommendation_controller, user_controller

api = Blueprint("api", __name__, url_prefix="/api")

# auth
api.add_url_rule("/auth/register", view_func=auth_controller.register, methods=["POST"])
api.add_url_rule("/auth/login", view_func=auth_controller.login, methods=["POST"])
api.add_url_rule("/auth/logout", view_func=auth_controller.logout, methods=["POST"])
api.add_url_rule("/auth/me", view_func=auth_controller.me)

# catalogue
api.add_url_rule("/movies/meta", view_func=movie_controller.meta)
api.add_url_rule("/movies", view_func=movie_controller.list_movies)
api.add_url_rule("/movies/<int:movie_id>", view_func=movie_controller.get_movie)
api.add_url_rule("/movies/<int:movie_id>/similar", view_func=movie_controller.similar)
api.add_url_rule("/movies/<int:movie_id>/poster", view_func=movie_controller.poster)

# signed-in user data
api.add_url_rule("/me/summary", view_func=user_controller.summary)
api.add_url_rule("/me/preferences", view_func=user_controller.get_preferences)
api.add_url_rule("/me/preferences", view_func=user_controller.update_preferences, methods=["PUT"])
api.add_url_rule("/me/ratings", view_func=user_controller.list_ratings)
api.add_url_rule("/me/ratings/<int:movie_id>", view_func=user_controller.put_rating, methods=["PUT"])
api.add_url_rule("/me/ratings/<int:movie_id>", view_func=user_controller.delete_rating, methods=["DELETE"])
api.add_url_rule("/me/watchlist", view_func=user_controller.list_watchlist)
api.add_url_rule("/me/watchlist/<int:movie_id>", view_func=user_controller.add_watchlist, methods=["PUT"])
api.add_url_rule("/me/watchlist/<int:movie_id>", view_func=user_controller.remove_watchlist, methods=["DELETE"])

# recommendations and fairness
api.add_url_rule("/recommendations", view_func=recommendation_controller.recommendations)
api.add_url_rule("/recommendations/compare", view_func=recommendation_controller.compare)
api.add_url_rule("/fairness/results", view_func=recommendation_controller.fairness_results)
api.add_url_rule("/fairness/config", view_func=recommendation_controller.fairness_config)
