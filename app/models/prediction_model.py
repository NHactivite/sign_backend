from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class SequenceIn(BaseModel):
    sequence:   List[List[float]] = Field(..., min_length=30, max_length=30)
    user_id:    str               = "anonymous"
    session_id: Optional[str]    = None


class PredictionDB(BaseModel):
    ts:          datetime
    user_id:     str
    session_id:  Optional[str]
    gesture_key: str
    confidence:  float
    top3:        List[Dict[str, Any]]
    demo_mode:   bool = False