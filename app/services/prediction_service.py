from typing import Any, Dict, List
from datetime import datetime

from app.core.database import get_db

COL = "predictions"


async def insert_prediction(doc: Dict[str, Any]) -> str:
    db  = get_db()
    res = await db[COL].insert_one(doc)
    return str(res.inserted_id)


async def get_recent_predictions(user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    db    = get_db()
    limit = max(1, min(200, int(limit)))
    docs  = (
        await db[COL]
        .find({"user_id": user_id}, {"_id": 0})
        .sort("ts", -1)
        .limit(limit)
        .to_list(length=limit)
    )
    return docs


async def get_all_recent(limit: int = 50) -> List[Dict[str, Any]]:
    db    = get_db()
    limit = max(1, min(500, int(limit)))
    docs  = (
        await db[COL]
        .find({}, {"_id": 0})
        .sort("ts", -1)
        .limit(limit)
        .to_list(length=limit)
    )
    return docs


def build_prediction_doc(
    *,
    user_id:     str,
    session_id:  str | None,
    gesture_key: str,
    confidence:  float,
    top3:        list,
    demo_mode:   bool,
    ts:          datetime,
) -> Dict[str, Any]:
    return {
        "ts":          ts,
        "user_id":     user_id,
        "session_id":  session_id,
        "gesture_key": gesture_key,
        "confidence":  round(confidence, 4),
        "top3":        top3,
        "demo_mode":   demo_mode,
    }