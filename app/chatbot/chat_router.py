"""
app/chatbot/chat_router.py
==========================
Socket.IO chatbot — same pattern as your reference project.
Uses Anthropic streaming instead of LangGraph/OpenAI.

Events emitted to client:
  ai_chunk   { text, threadId }
  ai_done    { threadId }
"""

import socketio
from app.chatbot.llm import stream_chat, get_history

sio = socketio.AsyncServer(cors_allowed_origins="*", async_mode="asgi")


@sio.event
async def connect(sid, environ):
    print("🔌 Chat client connected:", sid)


@sio.event
async def disconnect(sid):
    print("❌ Chat client disconnected:", sid)


@sio.on("human_message")
async def handle_human_message(sid, data):
    user_input = (data or {}).get("message", "")
    thread_id  = (data or {}).get("threadId", sid)

    async for chunk in stream_chat(user_input, thread_id):
        await sio.emit("ai_chunk", {"text": chunk, "threadId": thread_id}, to=sid)

    await sio.emit("ai_done", {"threadId": thread_id}, to=sid)


@sio.on("message_history")
async def handle_history(sid, data):
    thread_id = (data or {}).get("threadId", "")
    history   = get_history(thread_id)
    await sio.emit("message_history", {"threadId": thread_id, "history": history}, to=sid)