"""Persist settled voice history through the local adapter's episodic store."""

import json
from queue import Empty, Full, Queue
from threading import Event, Thread
from uuid import uuid4

import httpx


class EpisodeRecorder:
    def __init__(self, tools, log):
        self.tools = tools
        self.log = log
        self.pending = Queue(maxsize=16)
        self.stop = Event()
        self.worker = Thread(target=self._write, name="phosphor-episodic-recording", daemon=True)

    def __enter__(self):
        status = self.tools.memory_status()
        if status.get("enabled") is not True:
            raise RuntimeError("the configured voice episode store is disabled")
        self.log(event="episodic_memory_ready", episodes=status.get("episodes", 0),
                 facts=status.get("facts", 0), cpu_embeddings=status.get("cpu_embeddings", False))
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join(timeout=5)

    def record(self, messages):
        transcript = messages[0]["content"]
        reply = " ".join(message["content"] for message in messages[1:]
                         if message["role"] == "assistant" and message.get("content"))
        receipts = []
        for message in messages[1:]:
            if message["role"] == "tool":
                receipt = json.loads(message["content"])
                receipts.append({"name": message["name"], "ok": receipt.get("status") == "ok"})
        if not transcript.strip():
            return
        try:
            self.pending.put_nowait({"id": str(uuid4()), "transcript": transcript[:16_384], "reply": reply[:18_000],
                                     "tools": receipts[:32]})
        except Full:
            self.log(event="episodic_memory_write_failed", error_type="QueueFull")

    def _write(self):
        while not self.stop.is_set() or not self.pending.empty():
            try:
                episode = self.pending.get(timeout=0.25)
            except Empty:
                continue
            try:
                if self.tools.remember_episode(episode).get("recorded") is not True:
                    raise ValueError("the episode store did not confirm the write")
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                self.log(event="episodic_memory_write_failed", error_type=type(error).__name__)
