from fastapi import APIRouter, Query
from app.services.prediction_service import get_recent_predictions, get_all_recent

router = APIRouter()


@router.get("/latest")
async def latest(
    limit:   int        = Query(20, ge=1, le=200),
    user_id: str | None = Query(None),
):
    if user_id:
        docs = await get_recent_predictions(user_id=user_id, limit=limit)
    else:
        docs = await get_all_recent(limit=limit)

    out = []
    for d in docs:
        if d.get("ts"):
            d["ts"] = d["ts"].isoformat()
        out.append(d)

    return out