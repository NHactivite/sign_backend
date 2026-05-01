"""
routes/health.py
================
Health check — shows model load status, sign count, device.
"""

import time
from fastapi import APIRouter, Request

router = APIRouter()
_start = time.time()


@router.get("/health")
async def health(request: Request):
    predictor = request.app.state.predictor
    bp        = request.app.state.batch_processor
    pending   = len(bp._queue)

    return {
        "status":        "ok",
        "uptime_s":      round(time.time() - _start),
        "model_loaded":  predictor.model is not None,
        "demo_mode":     predictor.demo_mode,
        "num_signs":     predictor.num_classes,
        "seq_len":       predictor.seq_len,
        "device":        str(predictor.device),
        "queue_pending": pending,
    }


@router.get("/labels")
async def labels(request: Request):
    """Return all gesture keys from label_map.json."""
    predictor = request.app.state.predictor
    return {
        "count":  predictor.num_classes,
        "labels": predictor.label_map,   # {index: gesture_key}
    }