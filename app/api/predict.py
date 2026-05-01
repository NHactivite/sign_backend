"""
app/api/predict.py
==================
POST /predict
  Accepts 30-frame MediaPipe landmark sequence from frontend.
  Queues for batch inference → saves to MongoDB → broadcasts via WebSocket.

POST /predict/frame  (fallback)
  Accepts base64 image, server runs MediaPipe.
"""

from datetime import datetime
import base64
import numpy as np

from fastapi import APIRouter, Request, HTTPException

from app.models.prediction_model import SequenceIn
from app.services.prediction_service import build_prediction_doc, insert_prediction
from app.websocket.manager import manager
from app.utils import json_safe

router = APIRouter()


# ─────────────────────────────────────────────────────────────
#  MAIN ENDPOINT — pre-extracted landmarks
# ─────────────────────────────────────────────────────────────

@router.post("/predict")
async def predict(request: Request, payload: SequenceIn):
    predictor       = request.app.state.predictor
    batch_processor = request.app.state.batch_processor

    # Validate shape (30, 159)
    seq = np.array(payload.sequence, dtype=np.float32)
    if seq.shape != (predictor.seq_len, 159):
        raise HTTPException(
            status_code=422,
            detail=f"Expected ({predictor.seq_len}, 159), got {seq.shape}. "
                   f"Send exactly {predictor.seq_len} frames of 159 landmark values."
        )

    # Batch inference — waits ≤50ms + GPU time
    try:
        result = await batch_processor.predict(seq)
    except TimeoutError:
        raise HTTPException(status_code=503, detail="Model inference timeout")

    # Persist to MongoDB
    ts  = datetime.utcnow()
    doc = build_prediction_doc(
        user_id    = payload.user_id,
        session_id = payload.session_id,
        gesture_key= result["gesture_key"],
        confidence = result["confidence"],
        top3       = result["top3"],
        demo_mode  = predictor.demo_mode,
        ts         = ts,
    )
    inserted_id = await insert_prediction(doc)

    # Broadcast live prediction to all connected WebSocket clients
    await manager.broadcast({
        "event": "prediction",
        "data":  json_safe({**doc, "id": inserted_id}),
    })

    return {
        "ok":         True,
        "id":         inserted_id,
        "user_id":    payload.user_id,
        "gesture_key":result["gesture_key"],
        "confidence": round(result["confidence"], 4),
        "top3":       result["top3"],
        "demo_mode":  predictor.demo_mode,
        "ts":         ts.isoformat(),
    }


# ─────────────────────────────────────────────────────────────
#  FALLBACK — raw base64 image (server runs MediaPipe)
# ─────────────────────────────────────────────────────────────

@router.post("/predict/frame")
async def predict_frame(request: Request, body: dict):
    """
    Accepts { frame_base64: str, user_id: str }.
    Server extracts landmarks and tiles to (30, 159).

    NOTE: less accurate than /predict — use only when client
    cannot run MediaPipe locally.
    Requires mediapipe installed: pip install mediapipe
    """
    frame_b64 = body.get("frame_base64", "")
    user_id   = body.get("user_id", "anonymous")

    try:
        frame_bytes = base64.b64decode(frame_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image")

    try:
        import cv2
        import mediapipe as mp

        nparr = np.frombuffer(frame_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mp_holistic = mp.solutions.holistic
        with mp_holistic.Holistic(static_image_mode=True,
                                  min_detection_confidence=0.5) as h:
            results = h.process(img)

        landmarks = _extract_landmarks(results)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"MediaPipe error: {e}")

    predictor       = request.app.state.predictor
    batch_processor = request.app.state.batch_processor

    # Tile single frame → (30, 159)
    seq = np.tile(landmarks, (predictor.seq_len, 1))

    try:
        result = await batch_processor.predict(seq)
    except TimeoutError:
        raise HTTPException(status_code=503, detail="Model inference timeout")

    return {
        "ok":          True,
        "user_id":     user_id,
        "gesture_key": result["gesture_key"],
        "confidence":  round(result["confidence"], 4),
        "top3":        result["top3"],
        "note":        "Single-frame — use /predict for better accuracy",
    }


def _extract_landmarks(results) -> np.ndarray:
    """Layout: left_hand(63) + right_hand(63) + pose(33) = 159."""
    def hand(h):
        if h:
            return np.array([[lm.x, lm.y, lm.z] for lm in h.landmark],
                             dtype=np.float32).flatten()
        return np.zeros(63, dtype=np.float32)

    def pose(p):
        if p:
            return np.array([[p.landmark[i].x, p.landmark[i].y, p.landmark[i].z]
                              for i in range(11, 22)], dtype=np.float32).flatten()
        return np.zeros(33, dtype=np.float32)

    return np.concatenate([
        hand(results.left_hand_landmarks),
        hand(results.right_hand_landmarks),
        pose(results.pose_landmarks),
    ])