"""Request-local, bounded bridge from synchronous local inference to ASGI."""
from __future__ import annotations

import asyncio
import queue
import threading


class StreamCancelled(Exception):
    """The client disconnected; do not start another inference or tool call."""


async def worker_events(work):
    """Run work(emit, check) off the event loop; yield events with backpressure.

    Cancellation is cooperative: an already-running OS action or blocking
    upstream read cannot be undone. The next checkpoint stops further work.
    """
    events = queue.Queue(maxsize=16)
    cancelled = threading.Event()

    def check():
        if cancelled.is_set():
            raise StreamCancelled()

    def emit(kind, value):
        while True:
            check()
            try:
                events.put((kind, value), timeout=0.1)
                return
            except queue.Full:
                continue

    def run():
        try:
            check()
            emit("result", work(emit, check))
        except StreamCancelled:
            pass
        except Exception as exc:
            try:
                emit("error", exc)
            except StreamCancelled:
                pass

    worker = asyncio.create_task(asyncio.to_thread(run))
    try:
        while True:
            try:
                kind, value = await asyncio.to_thread(events.get, True, 0.1)
            except queue.Empty:
                if worker.done():
                    await worker
                    return
                continue
            if kind == "error":
                raise value
            yield kind, value
            if kind == "result":
                return
    finally:
        cancelled.set()
        # Do not wait for a blocking tool or network read on disconnect.
        # The worker owns its resources and will release them at its next check.


class VisibleText:
    """Hide explicit model protocol markers, even across token boundaries.

    Native Ollama thinking is never passed to this class. If the model writes
    a tool-call marker in ordinary text, suppress the rest of that round.
    """
    _markers = ("<think>", "</think>", "<tool_call", "<function=")

    def __init__(self):
        self.pending = ""
        self.thinking = False
        self.muted = False

    def feed(self, text, *, final=False):
        if self.muted:
            return ""
        self.pending += text
        parts = []
        while self.pending:
            low = self.pending.lower()
            markers = ("</think>",) if self.thinking else self._markers
            hits = [(low.find(m), m) for m in markers if m in low]
            if hits:
                index, marker = min(hits)
                if not self.thinking:
                    parts.append(self.pending[:index])
                self.pending = self.pending[index + len(marker):]
                if marker == "<think>":
                    self.thinking = True
                elif marker == "</think>":
                    self.thinking = False
                else:
                    self.muted = True
                    self.pending = ""
                    break
                continue
            # Retain only a suffix that could become a protocol marker.
            keep = max((n for m in markers for n in range(1, len(m))
                        if low.endswith(m[:n])), default=0)
            if final:
                if not self.thinking and not keep:
                    parts.append(self.pending)
                elif not self.thinking and keep:
                    parts.append(self.pending[:-keep])
                self.pending = ""
            else:
                if not self.thinking:
                    parts.append(self.pending[:-keep] if keep else self.pending)
                self.pending = self.pending[-keep:] if keep else ""
            break
        return "".join(parts)
