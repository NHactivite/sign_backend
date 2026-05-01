from fastapi import WebSocket
from starlette.websockets import WebSocketState


class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
        print("✅ WS CONNECTED  | clients =", len(self.active))

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)
        print("⚠️  WS DISCONNECTED | clients =", len(self.active))

    async def broadcast(self, message: dict):
        if not self.active:
            return

        dead = []
        for ws in self.active:
            try:
                if ws.client_state != WebSocketState.CONNECTED:
                    dead.append(ws)
                    continue
                await ws.send_json(message)
            except Exception as e:
                print("❌ SEND FAILED:", e)
                dead.append(ws)

        for ws in dead:
            self.disconnect(ws)

        print("📢 BROADCAST  event =", message.get("event"),
              "| clients =", len(self.active))


manager = ConnectionManager()