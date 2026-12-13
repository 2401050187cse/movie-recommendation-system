from functools import lru_cache

from backend.app.services.recommendation_service import (
    RecommendationService,
)

from backend.app.services.movie_service import MovieService

from backend.app.services.evaluation_service import (
    EvaluationService,
)


@lru_cache(maxsize=1)
def get_recommendation_service():
    return RecommendationService()


@lru_cache(maxsize=1)
def get_movie_service():
    return MovieService()


@lru_cache(maxsize=1)
def get_evaluation_service():
    return EvaluationService()