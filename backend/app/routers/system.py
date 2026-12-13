from fastapi import APIRouter, Depends

from backend.app.dependencies import get_evaluation_service

from backend.app.services.evaluation_service import (
    EvaluationService,
)


router = APIRouter(
    prefix="/system",
    tags=["System"],
)


@router.get("/info")
def get_system_information(
    service: EvaluationService = Depends(
        get_evaluation_service
    ),
):

    return service.get_system_information()