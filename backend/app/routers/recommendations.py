from typing import Literal

from fastapi import APIRouter, Depends, Path, Query

from backend.app.dependencies import get_recommendation_service
from backend.app.services.recommendation_service import (
    RecommendationService,
)
from backend.app.config import DEFAULT_TOP_K, MAX_TOP_K


router = APIRouter(tags=["Recommendations"])


@router.get("/recommendations/{user_id}")
def get_recommendations(
    user_id: int = Path(..., ge=1),
    method: Literal["item", "user"] = Query("item"),
    top_k: int = Query(
        DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
    ),
    service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    recommendations = service.recommend(
        user_id=user_id,
        method=method,
        top_k=top_k,
    )

    return {
        "user_id": user_id,
        "method": method,
        "requested_count": top_k,
        "total_recommendations": len(recommendations),
        "recommendations": recommendations,
    }


@router.get("/users/{user_id}/history")
def get_user_history(
    user_id: int = Path(..., ge=1),
    service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    history = service.get_user_history(user_id)

    return {
        "user_id": user_id,
        "total_ratings": len(history),
        "history": history,
    }


@router.get("/popular")
def get_popular_movies(
    top_k: int = Query(
        DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
    ),
    service: RecommendationService = Depends(
        get_recommendation_service
    ),
):
    movies = service.get_popular_movies(top_k=top_k)

    return {
        "total_recommendations": len(movies),
        "recommendations": movies,
    }