from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import (
    APP_NAME,
    APP_VERSION,
    APP_DESCRIPTION,
    ALLOWED_ORIGINS,
    API_PREFIX,
)

from backend.app.routers import (
    recommendations,
    movies,
    evaluation,
    system,
)


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


app.include_router(
    recommendations.router,
    prefix=API_PREFIX,
)

app.include_router(
    movies.router,
    prefix=API_PREFIX,
)

app.include_router(
    evaluation.router,
    prefix=API_PREFIX,
)

app.include_router(
    system.router,
    prefix=API_PREFIX,
)


@app.get("/", tags=["System"])
def root():
    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "service": APP_NAME,
        "version": APP_VERSION,
    }