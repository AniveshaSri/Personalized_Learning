# backend/main.py
"""
FastAPI main application for AI-Driven Student Learning Pathways.

Endpoints:
- POST /signup
- POST /login
- GET  /check-auth?token=<token>
- POST /predict
- GET  /dashboard/{email}
- POST /quiz/submit
- GET  /ai/recommend/{email}

Notes:
- This uses in-memory user/session storage for simplicity (replace with DB later).
- Requires model artifacts in backend/ml_model/:
    - model.pkl
    - scaler.pkl
    - labelencoder_learning_style.pkl
    - meta.json
- Requires sentence-transformers installed and will download model weights on first run.
"""

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from pathlib import Path
import joblib
import json
import numpy as np
import uuid
import time
import traceback

# Optional: for logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try imports that may be missing
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

APP_ROOT = Path(__file__).resolve().parent
ML_DIR = APP_ROOT / "ml_model"

# -----------------------------------------------------------------------------
# Load model artifacts (defensive)
# -----------------------------------------------------------------------------
model = None
scaler = None
labelencoder = None
meta = None
embedder = None
EMBED_MODEL_NAME = None
embedding_dim = None

def load_artifacts():
    global model, scaler, labelencoder, meta, embedder, EMBED_MODEL_NAME, embedding_dim
    try:
        if not ML_DIR.exists():
            raise FileNotFoundError(f"ml_model directory not found at {ML_DIR}. Run training first.")
        # model
        mfile = ML_DIR / "model.pkl"
        if mfile.exists():
            model = joblib.load(mfile)
            logger.info("Loaded model.pkl")
        else:
            logger.warning("model.pkl not found in ml_model/ - /predict will fail until model is trained.")

        # scaler
        sfile = ML_DIR / "scaler.pkl"
        if sfile.exists():
            scaler = joblib.load(sfile)
            logger.info("Loaded scaler.pkl")
        else:
            logger.warning("scaler.pkl not found.")

        # label encoder
        lfile = ML_DIR / "labelencoder_learning_style.pkl"
        if lfile.exists():
            labelencoder = joblib.load(lfile)
            logger.info("Loaded labelencoder_learning_style.pkl")
        else:
            logger.warning("labelencoder_learning_style.pkl not found.")

        # meta
        mjson = ML_DIR / "meta.json"
        if mjson.exists():
            meta = json.load(open(mjson, "r"))
            EMBED_MODEL_NAME = meta.get("embedding_model", "all-MiniLM-L6-v2")
            embedding_dim = meta.get("embedding_dim", None)
            logger.info("Loaded meta.json")
        else:
            logger.warning("meta.json not found.")

        # embedding model (sentence-transformers) - optional but required for /predict that accepts topic text
        if SentenceTransformer is not None:
            try:
                model_name = EMBED_MODEL_NAME or "all-MiniLM-L6-v2"
                logger.info(f"Loading embedder model '{model_name}' (this may download weights)...")
                embedder = SentenceTransformer(model_name)
                logger.info("Embedder loaded.")
            except Exception as e:
                logger.exception("Failed to load sentence-transformers model: %s", e)
                embedder = None
        else:
            logger.warning("sentence-transformers not installed; install it to enable text embeddings.")

    except Exception as e:
        logger.exception("Error loading model artifacts: %s", e)

# load at startup
load_artifacts()

# -----------------------------------------------------------------------------
# FastAPI app
# -----------------------------------------------------------------------------
app = FastAPI(title="AI-Learning-Pathways API")

# CORS — allow frontend origin/s. Use ["*"] for dev.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Simple in-memory user & session store (replace with DB for production)
# -----------------------------------------------------------------------------
users: Dict[str, Dict[str, Any]] = {
    # example pre-created admin
    "admin@example.com": {"password": "admin123", "role": "admin", "name": "Administrator", "email":"admin@example.com"}
}
# token -> email
sessions: Dict[str, Dict[str, Any]] = {}
# quiz results store: email -> list of quiz result dicts
quiz_results: Dict[str, List[Dict[str, Any]]] = {}
# last prediction store: email -> last prediction dict
last_prediction: Dict[str, Dict[str, Any]] = {}

# -----------------------------------------------------------------------------
# Helper utilities
# -----------------------------------------------------------------------------
def create_token():
    return str(uuid.uuid4())

def check_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    s = sessions.get(token)
    return s

def require_token(token: str = None):
    user = check_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    return user

def encode_learning_style(ls: str) -> int:
    """Encode learning style using the loaded labelencoder if possible, otherwise use simple mapping."""
    if ls is None:
        ls = "other"
    ls = str(ls).lower().strip()
    try:
        if labelencoder is not None:
            classes_lower = [c.lower() for c in labelencoder.classes_]
            if ls in classes_lower:
                idx = classes_lower.index(ls)
                return int(idx)
            # try to find 'other' fallback
            if 'other' in classes_lower:
                return int(classes_lower.index('other'))
            return 0
    except Exception:
        pass
    # fallback mapping
    fallback = {"visual":0,"auditory":1,"reading":2,"kinesthetic":3,"other":4}
    return fallback.get(ls, 4)

def embed_topic_text(text: str):
    """Return embedding vector using embedder; returns numpy array of length embedding_dim or raises."""
    if embedder is None:
        raise RuntimeError("Embedding model is not loaded. Install sentence-transformers and ensure embedder loads.")
    if text is None:
        text = "programming basics"
    # encode returns np.array
    vec = embedder.encode([str(text)], show_progress_bar=False)[0]
    return np.array(vec, dtype=float)

def build_input_vector(study_hours: float, performance_score: float, learning_style_str: str, topic_text: str):
    """Build the full input vector in the SAME order used during training.
       Order used in training: [learning_style_enc, study_hours, performance_score] + topic_embedding"""
    ls_enc = encode_learning_style(learning_style_str)
    small = np.array([ls_enc, float(study_hours), float(performance_score)], dtype=float).reshape(1,-1)
    emb = embed_topic_text(topic_text).reshape(1,-1)
    X = np.hstack([small, emb])  # shape (1, 3+embedding_dim)
    return X

def map_level_to_path(level_value: float):
    """Map numeric level (0-100) to a list of recommended topics/roadmap.
       Customize this mapping to match your domain & course taxonomy."""
    if level_value < 40:
        return [
            "Beginner: Programming Fundamentals",
            "Beginner: Python Basics",
            "Beginner: Problem Solving and Logic"
        ]
    if level_value < 75:
        return [
            "Intermediate: Data Structures & Algorithms",
            "Intermediate: Data Analysis (pandas)",
            "Intermediate: Web/Backend Fundamentals"
        ]
    return [
        "Advanced: Machine Learning and Deep Learning",
        "Advanced: System Design & Projects",
        "Advanced: Productionizing Models"
    ]

# -----------------------------------------------------------------------------
# Pydantic models
# -----------------------------------------------------------------------------
class SignupRequest(BaseModel):
    name: str
    email: EmailStr
    password: str
    role: Optional[str] = "student"

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class PredictRequest(BaseModel):
    # user-provided
    topic_name: Optional[str] = "programming basics"
    study_hours: Optional[float] = 0.0
    performance_score: Optional[float] = 50.0
    learning_style: Optional[str] = "other"
    email: Optional[EmailStr] = None  # optional, used to store last prediction

class QuizSubmitRequest(BaseModel):
    email: EmailStr
    path_name: str
    quiz_id: Optional[str] = None
    total_questions: int
    correct_answers: int
    time_taken_seconds: Optional[int] = None

# -----------------------------------------------------------------------------
# Authentication endpoints
# -----------------------------------------------------------------------------
@app.post("/signup")
def signup(payload: SignupRequest):
    email = payload.email.lower()
    if email in users:
        raise HTTPException(status_code=400, detail="User already exists")
    users[email] = {
        "name": payload.name,
        "email": email,
        "password": payload.password,
        "role": payload.role
    }
    return {"message": "Signup success", "email": email}

@app.post("/login")
def login(payload: LoginRequest):
    email = payload.email.lower()
    user = users.get(email)
    if not user or user.get("password") != payload.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token()
    sessions[token] = {
        "email": email,
        "role": user.get("role", "student"),
        "name": user.get("name"),
        "created_at": time.time()
    }
    return {"message": "Login success", "token": token, "role": user.get("role", "student"), "name": user.get("name")}

@app.get("/check-auth")
def check_auth(token: Optional[str] = None):
    user = check_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    return {"ok": True, "user": user}

# -----------------------------------------------------------------------------
# Predict endpoint (core AI recommendation)
# -----------------------------------------------------------------------------
@app.post("/predict")
def predict(req: PredictRequest):
    """
    Expects JSON body:
    {
      "topic_name": "Data Science",
      "study_hours": 3.5,
      "performance_score": 72.0,
      "learning_style": "visual",
      "email": "student@example.com"   # optional
    }
    Returns numeric recommended level and recommended path (list of topics).
    """
    # Defensive checks
    if model is None:
        raise HTTPException(status_code=500, detail="ML model not loaded. Run training and place model.pkl in ml_model/")

    # Ensure embedding model exists
    if embedder is None:
        raise HTTPException(status_code=500, detail="Embedding model not loaded. Install sentence-transformers and ensure embedding model is available.")

    try:
        topic_text = req.topic_name or "programming basics"
        study_hours = float(req.study_hours or 0.0)
        perf = float(req.performance_score or 50.0)
        learning_style = req.learning_style or "other"

        # Build feature vector (unscaled) same as training script
        X_raw = build_input_vector(study_hours, perf, learning_style, topic_text)  # shape (1, 3+emb)
        # scale
        if scaler is not None:
            Xs = scaler.transform(X_raw)
        else:
            Xs = X_raw

        # predict
        level_val = float(model.predict(Xs)[0])
        level_val = float(np.clip(level_val, 0.0, 100.0))
        path = map_level_to_path(level_val)

        resp = {
            "recommended_level": round(level_val, 2),
            "recommended_path": path,
            "input_used": {
                "topic_name": topic_text,
                "study_hours": study_hours,
                "performance_score": perf,
                "learning_style": learning_style
            }
        }

        # store last prediction for user if email provided
        if req.email:
            last_prediction[req.email.lower()] = resp

        return resp

    except Exception as e:
        logger.exception("Error in /predict: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------------------------------------------------------------
# Dashboard and quiz endpoints (simple in-memory)
# -----------------------------------------------------------------------------
@app.get("/dashboard/{email}")
def dashboard(email: str, token: Optional[str] = None):
    # token optional — allow public demo
    email = email.lower()
    # fetch last prediction and quiz summary
    pred = last_prediction.get(email)
    quizzes = quiz_results.get(email, [])
    # compute simple progress metric from quizzes (avg correctness)
    if quizzes:
        avg = float(np.mean([ (q['correct_answers'] / max(1, q['total_questions']))*100 for q in quizzes ]))
    else:
        avg = None

    return {
        "email": email,
        "last_prediction": pred,
        "quiz_count": len(quizzes),
        "avg_quiz_score_percent": round(avg,2) if avg is not None else None,
        "notes": "This dashboard is a demo. Connect to DB to enable persistent storage."
    }

@app.post("/quiz/submit")
def quiz_submit(payload: QuizSubmitRequest):
    email = payload.email.lower()
    rec = {
        "quiz_id": payload.quiz_id or str(uuid.uuid4()),
        "path_name": payload.path_name,
        "total_questions": payload.total_questions,
        "correct_answers": payload.correct_answers,
        "time_taken_seconds": payload.time_taken_seconds or 0,
        "timestamp": time.time()
    }
    quiz_results.setdefault(email, []).append(rec)

    # basic analysis
    score_percent = (payload.correct_answers / max(1, payload.total_questions)) * 100
    feedback = "Good"
    if score_percent < 40:
        feedback = "Struggling — revisit basics"
    elif score_percent < 75:
        feedback = "Improving — practice more"
    else:
        feedback = "Strong — proceed forward"

    # Optionally: update last_prediction or retrain flags here (not implemented)
    return {
        "message": "Quiz saved",
        "score_percent": round(score_percent,2),
        "feedback": feedback,
        "stored_quiz": rec
    }

@app.get("/ai/recommend/{email}")
def get_last_recommend(email: str):
    email = email.lower()
    pred = last_prediction.get(email)
    if not pred:
        raise HTTPException(status_code=404, detail="No prediction found for this user")
    return pred

# -----------------------------------------------------------------------------
# Health & info
# -----------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "AI Learning Pathways",
        "status": "running",
        "model_loaded": model is not None,
        "embedder_loaded": embedder is not None,
        "available_endpoints": ["/signup", "/login", "/predict", "/dashboard/{email}", "/quiz/submit"]
    }

# -----------------------------------------------------------------------------
# Development helper: reload artifacts without restarting server
# -----------------------------------------------------------------------------
@app.post("/reload-artifacts")
def reload_artifacts(secret: Optional[str] = None):
    # add a simple protection in dev: require a secret token or run locally
    load_artifacts()
    return {"ok": True, "model_loaded": model is not None, "embedder_loaded": embedder is not None}

# -----------------------------------------------------------------------------
# If you run uvicorn main:app --reload this file serves the API.
# -----------------------------------------------------------------------------

