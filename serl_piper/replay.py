from __future__ import annotations

import json
from collections import deque
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import urllib.request

import numpy as np
import torch


# #region debug-point B:replay-report
def _debug_report(hypothesis_id: str, location: str, msg: str, data=None) -> None:
    _env = Path(__file__).resolve().parents[1] / ".dbg" / "piper-serl-runtime.env"
    _url = "http://127.0.0.1:7777/event"
    _session = "piper-serl-runtime"
    try:
        content = _env.read_text(encoding="utf-8")
        for line in content.splitlines():
            if line.startswith("DEBUG_SERVER_URL="):
                _url = line.split("=", 1)[1]
            elif line.startswith("DEBUG_SESSION_ID="):
                _session = line.split("=", 1)[1]
    except Exception:
        pass
    try:
        payload = {
            "sessionId": _session,
            "runId": "post-fix",
            "hypothesisId": hypothesis_id,
            "location": location,
            "msg": msg,
            "data": data or {},
        }
        request = urllib.request.Request(
            _url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(request, timeout=1.0).read()
    except Exception:
        pass
# #endregion


@dataclass
class ReplayBufferConfig:
    capacity: int = 100_000
    batch_size: int = 128
    warmup_steps: int = 2_000
    min_size: int = 1_000
    sample_timeout_s: float = 30.0


class AsyncReplayBuffer:
    def __init__(self, obs_shape, action_shape, config: ReplayBufferConfig):
        self.config = config
        self.capacity = int(config.capacity)
        self.obs = deque(maxlen=self.capacity)
        self.next_obs = deque(maxlen=self.capacity)
        self.actions = deque(maxlen=self.capacity)
        self.rewards = deque(maxlen=self.capacity)
        self.discounts = deque(maxlen=self.capacity)
        self.dones = deque(maxlen=self.capacity)
        self.is_demo = deque(maxlen=self.capacity)

        self._index = 0
        self._size = 0
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        self._incoming: "queue.Queue[Optional[Dict[str, np.ndarray]]]" = queue.Queue(maxsize=50_000)
        self._writer = threading.Thread(target=self._writer_loop, daemon=True)
        self._closed = False
        self._writer.start()

    def __len__(self) -> int:
        with self._lock:
            return self._size

    @property
    def num_inflight(self) -> int:
        return self._incoming.qsize()

    def close(self) -> None:
        self._closed = True
        self._incoming.put(None)
        self._writer.join(timeout=5.0)

    def enqueue(self, transition: Dict[str, np.ndarray], block: bool = True, timeout: float = 1.0) -> None:
        self._incoming.put(transition, block=block, timeout=timeout)
        # #region debug-point B:replay-enqueue
        if self._incoming.qsize() <= 3:
            _debug_report(
                "B",
                "replay.py:enqueue",
                "[DEBUG] replay accepted transition into async queue",
                {"incoming_qsize": self._incoming.qsize()},
            )
        # #endregion

    def push(self, transition: Dict[str, np.ndarray]) -> None:
        with self._lock:
            idx = self._index
            self.obs.append(np.asarray(transition["observation"], dtype=np.uint8))
            self.next_obs.append(np.asarray(transition["next_observation"], dtype=np.uint8))
            self.actions.append(np.asarray(transition["action"], dtype=np.float32))
            self.rewards.append(np.asarray(transition["reward"], dtype=np.float32))
            self.discounts.append(np.asarray(transition["discount"], dtype=np.float32))
            self.dones.append(np.asarray(transition["done"], dtype=np.float32))
            self.is_demo.append(np.asarray(transition.get("is_demo", [0.0]), dtype=np.float32))

            self._index = (self._index + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)
            self._not_empty.notify_all()
            # #region debug-point B:replay-push
            if self._size <= 3:
                _debug_report(
                    "B",
                    "replay.py:push",
                    "[DEBUG] replay writer committed transition",
                    {"size": self._size, "index": self._index},
                )
            # #endregion

    def sample(
        self,
        device: Optional[torch.device] = None,
        batch_size: Optional[int] = None,
        min_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = int(batch_size or self.config.batch_size)
        min_size = int(min_size if min_size is not None else max(self.config.min_size, batch_size))
        deadline = time.time() + self.config.sample_timeout_s
        wait_started_at = time.time()
        with self._lock:
            while self._size < min_size:
                remaining = deadline - time.time()
                if remaining <= 0:
                    # #region debug-point B:replay-timeout
                    _debug_report(
                        "B",
                        "replay.py:sample_timeout",
                        "[DEBUG] replay sample warmup timeout",
                        {"size": self._size, "min_size": min_size, "batch_size": batch_size},
                    )
                    # #endregion
                    raise TimeoutError("Replay buffer warmup timed out before enough samples were available.")
                self._not_empty.wait(timeout=min(1.0, remaining))

            obs_data = list(self.obs)
            next_obs_data = list(self.next_obs)
            action_data = list(self.actions)
            reward_data = list(self.rewards)
            discount_data = list(self.discounts)
            done_data = list(self.dones)
            demo_data = list(self.is_demo)
            indices = np.random.randint(0, self._size, size=batch_size)
            batch = {
                "observations": np.stack([obs_data[i] for i in indices], axis=0),
                "actions": np.stack([action_data[i] for i in indices], axis=0),
                "rewards": np.stack([reward_data[i] for i in indices], axis=0),
                "discounts": np.stack([discount_data[i] for i in indices], axis=0),
                "next_observations": np.stack([next_obs_data[i] for i in indices], axis=0),
                "dones": np.stack([done_data[i] for i in indices], axis=0),
                "is_demo": np.stack([demo_data[i] for i in indices], axis=0),
            }
            # #region debug-point B:replay-sample
            waited_s = time.time() - wait_started_at
            if waited_s > 0.05:
                _debug_report(
                    "B",
                    "replay.py:sample",
                    "[DEBUG] replay sample returned after wait",
                    {"waited_s": round(waited_s, 4), "size": self._size},
                )
            # #endregion

        if device is None:
            return {key: torch.from_numpy(value) for key, value in batch.items()}
        return {key: torch.as_tensor(value, device=device) for key, value in batch.items()}

    def stats(self) -> Dict[str, float]:
        with self._lock:
            return {
                "replay_size": float(self._size),
                "replay_capacity": float(self.capacity),
                "replay_fill_ratio": float(self._size / self.capacity),
                "replay_inflight": float(self._incoming.qsize()),
            }

    def _writer_loop(self) -> None:
        while True:
            item = self._incoming.get()
            if item is None:
                return
            self.push(item)


class AsyncReplayIterator:
    def __init__(
        self,
        replay_buffer: AsyncReplayBuffer,
        device: Optional[torch.device] = None,
        batch_size: Optional[int] = None,
        min_size: Optional[int] = None,
    ):
        self.replay_buffer = replay_buffer
        self.device = device
        self.batch_size = batch_size
        self.min_size = min_size

    def __iter__(self) -> "AsyncReplayIterator":
        return self

    def __next__(self) -> Dict[str, torch.Tensor]:
        return self.replay_buffer.sample(
            device=self.device,
            batch_size=self.batch_size,
            min_size=self.min_size,
        )


def concat_batches(
    first_batch: Dict[str, torch.Tensor],
    second_batch: Dict[str, torch.Tensor],
    dim: int = 0,
) -> Dict[str, torch.Tensor]:
    output: Dict[str, torch.Tensor] = {}
    for key, value in first_batch.items():
        other = second_batch[key]
        if isinstance(value, dict):
            output[key] = concat_batches(value, other, dim=dim)
        else:
            output[key] = torch.cat([value, other], dim=dim)
    return output
