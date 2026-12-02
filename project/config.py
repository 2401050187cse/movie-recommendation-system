from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset files
MOVIES_FILE = RAW_DATA_DIR / "movies.csv"
RATINGS_FILE = RAW_DATA_DIR / "ratings.csv"
TAGS_FILE = RAW_DATA_DIR / "tags.csv"
LINKS_FILE = RAW_DATA_DIR / "links.csv"

# Model directory
MODELS_DIR = BASE_DIR / "project" / "models"

# Model configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_K = 10
MIN_RATINGS = 10
RELEVANCE_THRESHOLD = 4.0
MIN_RATING = 0.5
MAX_RATING = 5.0