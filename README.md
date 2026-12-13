# Movie Recommendation System

## Project Overview

A machine learning-based Movie Recommendation System that generates personalized movie recommendations using historical user ratings, collaborative filtering, cosine similarity and popularity-based ranking.

The system includes data preprocessing, sparse matrix construction, model training, recommendation generation, model optimization, cold-start handling, performance evaluation, automated testing and an interactive command-line application.

## Project Objectives

- Generate personalized movie recommendations.
- Implement item-based and user-based collaborative filtering.
- Calculate movie and user similarities using cosine similarity.
- Filter previously rated movies from recommendations.
- Handle new users and movies using popularity-based recommendations.
- Evaluate and optimize recommendation performance.
- Prevent direct training and testing data overlap.
- Provide a reproducible machine learning training pipeline.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14.2 | Programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Cosine similarity and machine learning |
| SciPy | Sparse matrix operations |
| Unittest | Automated testing |
| MovieLens | Movie ratings dataset |
| VS Code | Development environment |
| Git and GitHub | Version control |

## Dataset

The project uses the MovieLens Latest Small dataset provided by GroupLens Research.

Dataset download:

https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Dataset information:

| Parameter | Value |
|---|---:|
| Total movies | 9,742 |
| Total users | 610 |
| Total ratings | 100,836 |
| Training ratings | 80,896 |
| Testing ratings | 19,940 |
| Training percentage | 80.23% |
| Testing percentage | 19.77% |
| Minimum rating | 0.5 |
| Maximum rating | 5.0 |
| Global training rating | 3.5141 |
| Matrix sparsity | 98.64% |

The dataset is not included in the repository. Download it from the official source and follow the accompanying dataset usage terms.

## System Architecture

```text
MovieLens Dataset
        |
        v
Data Loading
        |
        v
Data Cleaning and Preprocessing
        |
        v
Chronological Train-Test Splitting
        |
        v
Sparse User-Item Interaction Matrix
        |
        v
Collaborative Filtering
        |
        +-- Item-Based Filtering
        |
        +-- User-Based Filtering
        |
        v
Cosine Similarity
        |
        v
Recommendation Scoring and Ranking
        |
        v
Model Optimization
        |
        v
Cold-Start Handling
        |
        v
Model Evaluation
        |
        v
Interactive Recommendation Application
```

## Project Structure

```text
movie-recommendation-system/
|
|-- tasks/
|   |-- task_01_installation.py
|   |-- task_02_dataset_exploration.py
|   |-- task_03_recommendation_basics.py
|
|-- project/
|   |-- src/
|   |   |-- __init__.py
|   |   |-- data_loader.py
|   |   |-- preprocessing.py
|   |   |-- train_test_split.py
|   |   |-- user_item_matrix.py
|   |   |-- item_based.py
|   |   |-- user_based.py
|   |   |-- similarity.py
|   |   |-- recommender.py
|   |   |-- popularity.py
|   |   |-- evaluation.py
|   |   |-- optimized_recommender.py
|   |   |-- optimized_evaluation.py
|   |
|   |-- models/
|   |-- notebooks/
|   |-- tests/
|   |   |-- test_preprocessing.py
|   |   |-- test_recommender.py
|   |   |-- test_cold_start.py
|   |   |-- test_evaluation.py
|   |
|   |-- config.py
|   |-- train.py
|   |-- main.py
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- screenshots/
|   |-- tasks/
|   |-- project/
|
|-- requirements.txt
|-- README.md
|-- .gitignore
```

Generated datasets, large model files and empty directories may not appear in the Git repository. They are created or populated during local setup and training.

## Core Features

### 1. Data Preprocessing

- Missing value detection and removal.
- Duplicate record removal.
- Rating range validation.
- Movie ID validation.
- Cleaned dataset generation.

### 2. Train-Test Splitting

- Approximately 80:20 training and testing split.
- Per-user chronological splitting.
- Training and testing interaction overlap validation.
- Training-only model construction.

### 3. Sparse User-Item Matrix

The system uses SciPy sparse matrices to efficiently store historical user ratings.

| Parameter | Value |
|---|---:|
| Matrix dimensions | 610 Ã— 9,742 |
| Total matrix cells | 5,942,620 |
| Stored training ratings | 80,896 |
| Matrix sparsity | 98.64% |
| Sparse matrix memory | Approximately 0.62 MiB |
| Equivalent dense matrix memory | Approximately 22.67 MiB |

### 4. Item-Based Collaborative Filtering

Recommends movies using similarities between movies based on historical user ratings.

### 5. User-Based Collaborative Filtering

Generates recommendations using the preferences of users with similar rating behavior.

### 6. Cosine Similarity

Cosine similarity measures the similarity between user or movie rating vectors.

```text
Cosine Similarity = (A Â· B) / (||A|| Ã— ||B||)
```

Generated similarity matrices:

- Item similarity matrix: 9,742 Ã— 9,742
- User similarity matrix: 610 Ã— 610

### 7. Recommendation Generation

- Personalized recommendation scoring.
- Previously rated movie exclusion.
- Duplicate recommendation prevention.
- Top-K recommendation ranking.
- Similar movie retrieval.

### 8. Cold-Start Handling

The system uses popularity-based recommendations when historical rating information is unavailable.

Popularity ranking incorporates:

- Average movie rating.
- Number of ratings.
- Global training rating.
- Minimum rating-count threshold.
- Bayesian weighted rating.

### 9. Model Optimization

The optimized recommendation engine incorporates:

- Minimum movie rating counts.
- Minimum recommendation support.
- Confidence-based rating estimation.
- Bayesian-smoothed movie rating priors.
- Rating-count-based ranking adjustments.

## Model Evaluation

The models are evaluated using:

- Precision@10
- Recall@10
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Recommendation coverage
- Prediction coverage

### Item-Based Model

| Metric | Baseline | Optimized |
|---|---:|---:|
| Precision@10 | 0.000169 | 0.059831 |
| Recall@10 | 0.000007 | 0.050851 |
| RMSE | 0.936954 | 0.929199 |
| MAE | 0.716959 | 0.713956 |
| Recommendation coverage (%) | 7.637036 | 1.077807 |
| Prediction coverage (%) | 91.529589 | 91.529589 |

### User-Based Model

| Metric | Baseline | Optimized |
|---|---:|---:|
| Precision@10 | 0.000508 | 0.061356 |
| Recall@10 | 0.001881 | 0.052934 |
| RMSE | 1.002388 | 0.976960 |
| MAE | 0.770657 | 0.755269 |
| Recommendation coverage (%) | 0.646684 | 0.790392 |
| Prediction coverage (%) | 91.529589 | 91.529589 |

### Evaluation Summary

- Both optimized models improved precision and recall.
- Both optimized models reduced rating prediction errors.
- The user-based model achieved better ranking metrics.
- The item-based model achieved lower rating prediction errors.
- Item-based recommendation coverage decreased after optimization.
- Prediction coverage remained unchanged.

Prediction coverage represents the percentage of held-out ratings for which predictions could be generated. It does not represent recommendation accuracy.

## Installation and Setup

### 1. Clone the Repository

Clone the repository using its GitHub URL and navigate to the project directory.

```powershell
cd movie-recommendation-system
```

### 2. Create a Virtual Environment

```powershell
py -3.14 -m venv .venv
```

### 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Download the Dataset

Download and extract the MovieLens Latest Small dataset into the following directory:

```text
data/raw/
```

The directory should contain:

```text
movies.csv
ratings.csv
tags.csv
links.csv
README.txt
```

## Execute Preparation Tasks

Run the following commands from the project root:

```powershell
python tasks/task_01_installation.py
python tasks/task_02_dataset_exploration.py
python tasks/task_03_recommendation_basics.py
```

## Train the Recommendation Models

Execute the complete training pipeline:

```powershell
python -m project.train
```

The training pipeline performs:

1. Dataset preprocessing.
2. Train-test splitting.
3. Sparse user-item matrix generation.
4. Item-based collaborative filtering.
5. User-based collaborative filtering.
6. Popularity-based model generation.
7. Baseline model evaluation.
8. Optimized model evaluation and comparison.
9. Automated machine learning testing.
10. Generated artifact verification.

## Command-Line Application

Start the interactive movie recommendation application:

```powershell
python -m project.main
```

The application supports movie search, personalized recommendations,
similar movies, popular movies, user rating history, cold-start
recommendations, model evaluation and system information.

## FastAPI Backend

The project includes a REST API built with FastAPI that integrates
the trained machine learning recommendation models.

### Backend Technology Stack

| Technology | Purpose |
|---|---|
| FastAPI | REST API development |
| Uvicorn | ASGI application server |
| Pydantic | Data validation |
| HTTPX | API testing support |
| Unittest | Automated testing |
| Pandas | Data processing |
| NumPy | Numerical computation |
| SciPy | Sparse matrix operations |
| Scikit-learn | Machine learning and cosine similarity |

### Backend Architecture

```text
Client Application
        |
        v
FastAPI REST API
        |
        v
API Routers
        |
        v
Service Layer
        |
        v
Machine Learning Recommendation Engine
        |
        v
Trained Models and Processed Dataset
```

### Backend Folder Structure

```text
backend/
â”œâ”€â”€ __init__.py
â”œâ”€â”€ app/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ main.py
â”‚   â”œâ”€â”€ config.py
â”‚   â”œâ”€â”€ dependencies.py
â”‚   â”œâ”€â”€ routers/
â”‚   â”‚   â”œâ”€â”€ __init__.py
â”‚   â”‚   â”œâ”€â”€ movies.py
â”‚   â”‚   â”œâ”€â”€ recommendations.py
â”‚   â”‚   â”œâ”€â”€ evaluation.py
â”‚   â”‚   â””â”€â”€ system.py
â”‚   â”œâ”€â”€ schemas/
â”‚   â”‚   â”œâ”€â”€ __init__.py
â”‚   â”‚   â”œâ”€â”€ movie.py
â”‚   â”‚   â”œâ”€â”€ recommendation.py
â”‚   â”‚   â””â”€â”€ evaluation.py
â”‚   â””â”€â”€ services/
â”‚       â”œâ”€â”€ __init__.py
â”‚       â”œâ”€â”€ movie_service.py
â”‚       â”œâ”€â”€ recommendation_service.py
â”‚       â””â”€â”€ evaluation_service.py
â””â”€â”€ tests/
    â”œâ”€â”€ __init__.py
    â”œâ”€â”€ test_movies.py
    â”œâ”€â”€ test_recommendations.py
    â”œâ”€â”€ test_evaluation.py
    â””â”€â”€ test_system.py
```

### Start the Backend Server

Complete the installation, dataset preparation and model training
steps before starting the backend.

From the project root, activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the development server:

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

### Backend URLs

| Service | URL |
|---|---|
| Backend API | http://127.0.0.1:8000 |
| Health Check | http://127.0.0.1:8000/health |
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| OpenAPI Schema | http://127.0.0.1:8000/openapi.json |

### REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Application health status |
| GET | /api/recommendations/{user_id} | Personalized movie recommendations |
| GET | /api/users/{user_id}/history | User rating history |
| GET | /api/popular | Popular movie recommendations |
| GET | /api/movies/search | Search movies by title |
| GET | /api/movies/{movie_id}/similar | Find similar movies |
| GET | /api/evaluation | Optimized model evaluation results |
| GET | /api/evaluation/comparison | Baseline and optimized model comparison |
| GET | /api/system/info | Dataset and system information |

### API Usage Examples

Item-based recommendations:

```text
GET /api/recommendations/1?method=item&top_k=10
```

User-based recommendations:

```text
GET /api/recommendations/1?method=user&top_k=10
```

New user recommendations using popularity fallback:

```text
GET /api/recommendations/9999?method=item&top_k=10
```

Movie search:

```text
GET /api/movies/search?title=Toy%20Story&limit=10
```

Similar movies:

```text
GET /api/movies/1/similar?top_k=10
```

Popular movies:

```text
GET /api/popular?top_k=10
```

User rating history:

```text
GET /api/users/1/history
```

Model evaluation:

```text
GET /api/evaluation
```

Model comparison:

```text
GET /api/evaluation/comparison
```

Dataset and system information:

```text
GET /api/system/info
```

### API Response Example

Example health-check response:

```json
{
  "status": "healthy",
  "service": "Movie Recommendation System API",
  "version": "1.0.0"
}
```

### Error Handling

The API validates request parameters and handles invalid user IDs,
invalid movie IDs, unsupported recommendation methods, invalid
recommendation counts and missing search parameters.

Unknown users receive popularity-based recommendations.
Movie searches without matches return an empty result.
Requests for unknown movie IDs return HTTP 404.

## Automated Testing

The project includes 100 automated tests covering machine learning
functionality and backend REST API functionality.

### Machine Learning Tests

| Test Module | Tests |
|---|---:|
| Data preprocessing | 10 |
| Recommendation engine | 13 |
| Cold-start handling | 10 |
| Model evaluation | 12 |
| Total | 45 |

Execute machine learning tests:

```powershell
python -m unittest discover -s project/tests -p "test_*.py" -v
```

### Backend API Tests

| Test Module | Tests |
|---|---:|
| System API | 8 |
| Recommendation API | 13 |
| Movie API | 16 |
| Evaluation API | 18 |
| Total | 55 |

Execute backend tests:

```powershell
python -m unittest discover -s backend/tests -p "test_*.py" -v
```

### Regression Testing Results

| Category | Passed | Failed |
|---|---:|---:|
| Machine Learning | 45 | 0 |
| Backend API | 55 | 0 |
| Total | 100 | 0 |

All 100 automated tests passed in the latest regression verification.

Passing these tests does not imply complete code coverage or
100 percent recommendation accuracy.

## Project Limitations

- Recommendations depend on historical MovieLens rating data.
- New users receive popularity-based recommendations rather than
  fully personalized recommendations.
- Optimized ranking metrics remain relatively low.
- Item-based recommendation coverage decreased after optimization.
- Model optimization was evaluated using the existing test split;
  independent final validation is recommended.
- Per-user chronological splitting is not a global temporal split.
- The health endpoint verifies application availability rather than
  complete model readiness.
- The API does not currently provide authentication or user accounts.
- The current backend is intended for local development.
- A non-blocking Starlette TestClient deprecation warning remains.

## Future Enhancements

- React-based responsive frontend.
- Interactive movie search and recommendation interface.
- Model evaluation dashboard.
- Frontend and backend integration.
- Content-based and hybrid recommendation methods.
- Independent model validation.
- User authentication and persistent user profiles.
- Cloud deployment and production monitoring.

## Dataset Attribution

This project uses the MovieLens Latest Small dataset provided by
GroupLens Research at the University of Minnesota.

Dataset information:
https://grouplens.org/datasets/movielens/

Dataset usage is subject to the terms provided by GroupLens.
