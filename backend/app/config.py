from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

APP_NAME = "Movie Recommendation System API"
APP_VERSION = "1.0.0"

APP_DESCRIPTION = (
    "Machine learning-based movie recommendation API "
    "using collaborative filtering and cosine similarity."
)

API_PREFIX = "/api"

HOST = "127.0.0.1"
PORT = 8000

DATA_DIR = BASE_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "project" / "models"

DEFAULT_TOP_K = 10
MAX_TOP_K = 100

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]