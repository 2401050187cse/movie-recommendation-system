from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
)

from backend.app.dependencies import get_movie_service
from backend.app.services.movie_service import MovieService
from backend.app.config import DEFAULT_TOP_K, MAX_TOP_K


router = APIRouter(
    prefix="/movies",
    tags=["Movies"],
)


@router.get("/search")
def search_movies(
    title: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(20, ge=1, le=100),
    service: MovieService = Depends(get_movie_service),
):

    if not title.strip():
        raise HTTPException(
            status_code=422,
            detail="Movie title cannot be empty.",
        )

    return service.search_movies(
        title=title,
        limit=limit,
    )


@router.get("/{movie_id}/similar")
def get_similar_movies(
    movie_id: int = Path(..., ge=1),
    top_k: int = Query(
        DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
    ),
    service: MovieService = Depends(get_movie_service),
):

    if not service.movie_exists(movie_id):
        raise HTTPException(
            status_code=404,
            detail="Movie not found.",
        )

    results = service.get_similar_movies(
        movie_id=movie_id,
        top_k=top_k,
    )

    return {
        "movie_id": movie_id,
        "requested_count": top_k,
        "total_recommendations": len(results),
        "recommendations": results,
    }