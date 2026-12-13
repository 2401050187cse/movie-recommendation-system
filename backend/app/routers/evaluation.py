from fastapi import APIRouter, Depends

from backend.app.dependencies import get_evaluation_service

from backend.app.services.evaluation_service import (
    EvaluationService,
)


router = APIRouter(
    prefix="/evaluation",
    tags=["Evaluation"],
)


@router.get("")
def get_evaluation_results(
    service: EvaluationService = Depends(
        get_evaluation_service
    ),
):

    results = service.get_evaluation_results()

    return {
        "model_type": "optimized",
        "total_models": len(results),
        "results": results,
    }


@router.get("/comparison")
def get_model_comparison(
    service: EvaluationService = Depends(
        get_evaluation_service
    ),
):

    results = service.get_model_comparison()

    return {
        "total_comparisons": len(results),
        "comparison": results,
    }