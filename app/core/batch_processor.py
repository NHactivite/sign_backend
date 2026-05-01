import asyncio
import time
import numpy as np
from typing import List


class _Item:
    __slots__ = ("sequence", "future", "ts")

    def __init__(self, sequence: np.ndarray, future: asyncio.Future):
        self.sequence = sequence
        self.future   = future
        self.ts       = time.monotonic()


class BatchProcessor:
    def __init__(self, predictor, batch_size: int = 32, interval_ms: int = 50):
        self.predictor  = predictor
        self.batch_size = batch_size
        self.interval   = interval_ms / 1000.0
        self._queue: List[_Item] = []
        self._lock    = asyncio.Lock()
        self._task    = None
        self._running = False

    async def start(self):
        self._running = True
        self._task = asyncio.create_task(self._loop())
        print(f"   BatchProcessor  batch_size={self.batch_size}  interval={int(self.interval*1000)}ms")

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def predict(self, sequence: np.ndarray) -> dict:
        loop   = asyncio.get_event_loop()
        future = loop.create_future()
        async with self._lock:
            self._queue.append(_Item(sequence, future))
        return await asyncio.wait_for(future, timeout=5.0)

    async def _loop(self):
        while self._running:
            await asyncio.sleep(self.interval)
            await self._flush()

    async def _flush(self):
        async with self._lock:
            if not self._queue:
                return
            batch       = self._queue[:self.batch_size]
            self._queue = self._queue[self.batch_size:]

        loop = asyncio.get_event_loop()
        try:
            results = await loop.run_in_executor(
                None,
                self.predictor.predict_batch,
                [item.sequence for item in batch],
            )
        except Exception as exc:
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)
            return

        for item, result in zip(batch, results):
            if not item.future.done():
                item.future.set_result(result)