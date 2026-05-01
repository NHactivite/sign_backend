"""
Hastabani FastAPI Backend
=========================
Matched exactly to train.py (v4-fixed):
  - Loads model.pt  (SignLSTM with TemporalAttention)
  - Loads label_map.json  ({index: gesture_key})
  - Input: (30, 159) landmark sequences from MediaPipe
  - Output: top predicted Assamese sign + confidence

Start:
  uvicorn main:app --reload --port 8000
  uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4  # production
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from app.api import health, predict
from app.models.prediction_model import SignPredictor
from utils.batch_processor import BatchProcessor
from routes import chat

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────────
    predictor = SignPredictor()
    await predictor.load()                          # loads model.pt + label_map.json

    batch_processor = BatchProcessor(
        predictor,
        batch_size=32,   # GPU processes 32 frames at once
        interval_ms=50   # flush every 50 ms
    )
    await batch_processor.start()

    # Share with all routes via app.state
    app.state.predictor       = predictor
    app.state.batch_processor = batch_processor

    print("✅  Hastabani backend ready")
    yield

    # ── Shutdown ─────────────────────────────────────────────
    await batch_processor.stop()
    print("🛑  Backend shut down")


app = FastAPI(
    title="Hastabani — Assamese Sign Language API",
    description="Real-time interpreter for Assamese Sign Language using AttentionLSTM (v4-fixed)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # lock down in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router,  prefix="/api")
app.include_router(predict.router, prefix="/api")
app.include_router(chat.router,    prefix="/api")