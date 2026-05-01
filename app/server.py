"""
app/server.py
=============
Entry point — mirrors your reference project's server.py exactly.

FastAPI handles REST + WebSocket.
Socket.IO handles chatbot.
Both mounted on the same ASGI app (socketio.ASGIApp).

Start:
  uvicorn app.server:app --reload --port 8000
  uvicorn app.server:app --host 0.0.0.0 --port 8000 --workers 4
"""

from dotenv import load_dotenv
load_dotenv()

from contextlib import asynccontextmanager
import socketio
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect

from app.core.config   import settings
from app.core.database import connect_db, close_db, get_db
from app.core.sign_model      import SignPredictor
from app.core.batch_processor import BatchProcessor
from app.websocket.manager    import manager
from app.utils                import json_safe

from app.api.predict import router as predict_router
from app.api.latest  import router as latest_router
from app.api.health  import router as health_router

from app.chatbot.chat_router import sio


# ─────────────────────────────────────────────────────────────
#  LIFESPAN
# ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Database ─────────────────────────────────────────────
    await connect_db()
    db = get_db()
    await db["predictions"].create_index([("ts", -1)])
    await db["predictions"].create_index([("user_id", 1), ("ts", -1)])
    print("✅  MongoDB connected")

    # ── Model ────────────────────────────────────────────────
    predictor = SignPredictor()
    await predictor.load()

    batch_processor = BatchProcessor(predictor, batch_size=32, interval_ms=50)
    await batch_processor.start()

    app.state.predictor       = predictor
    app.state.batch_processor = batch_processor

    print("✅  Hastabani backend ready\n")
    yield

    # ── Shutdown ─────────────────────────────────────────────
    await batch_processor.stop()
    await close_db()
    print("🛑  Backend shut down")


# ─────────────────────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────────────────────

fastapi_app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)

fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # lock down in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── REST routers ─────────────────────────────────────────────
fastapi_app.include_router(health_router,  tags=["health"])
fastapi_app.include_router(predict_router, tags=["predict"])
fastapi_app.include_router(latest_router,  tags=["latest"])


# ─────────────────────────────────────────────────────────────
#  WEBSOCKET  — live prediction broadcast (same as reference)
# ─────────────────────────────────────────────────────────────

@fastapi_app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        # Send snapshot of last 10 predictions on connect
        db   = get_db()
        docs = await db["predictions"].find({}, {"_id": 0}).sort("ts", -1).limit(10).to_list(10)
        await ws.send_json({
            "event": "predictions_snapshot",
            "data":  json_safe(docs),
        })

        while True:
            await ws.receive_text()   # keep-alive

    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(ws)


# ─────────────────────────────────────────────────────────────
#  MOUNT SOCKET.IO — same pattern as reference project
# ─────────────────────────────────────────────────────────────

app = socketio.ASGIApp(sio, other_asgi_app=fastapi_app)