from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pyspacemouse
except ImportError:
    pyspacemouse = None


class SpaceMouseExpert:
    """
    Piper-adapted SpaceMouse expert.

    Unlike the original hil-serl franka version, Piper only consumes 4-D actions:
    xyz translation plus gripper open/close. Rotational axes are ignored here.
    """

    def __init__(self, action_scale: float = 2.0, deadzone: float = 1e-3):
        self.action_scale = float(action_scale)
        self.deadzone = float(deadzone)
        self._lock = threading.Lock()
        self._running = True
        self._connected = False
        self._latest_action = np.zeros(4, dtype=np.float32)
        self._latest_buttons = [0, 0]
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    def _reader_loop(self) -> None:
        if pyspacemouse is None:
            return

        try:
            with pyspacemouse.open() as device:
                with self._lock:
                    self._connected = True
                while self._running:
                    state = device.read()
                    if state is None:
                        time.sleep(0.01)
                        continue

                    action = np.zeros(4, dtype=np.float32)
                    action[0] = np.clip(state.x * self.action_scale, -1.0, 1.0)
                    action[1] = np.clip(state.y * self.action_scale, -1.0, 1.0)
                    action[2] = np.clip(state.z * self.action_scale, -1.0, 1.0)

                    left = int(bool(state.buttons[0])) if len(state.buttons) > 0 else 0
                    right = int(bool(state.buttons[1])) if len(state.buttons) > 1 else 0
                    if left:
                        action[3] = 1.0
                    elif right:
                        action[3] = -1.0
                    else:
                        action[3] = 0.0

                    with self._lock:
                        self._latest_action = action
                        self._latest_buttons = [left, right]
                    time.sleep(0.005)
        except Exception:
            with self._lock:
                self._connected = False

    def get_action(self) -> Tuple[np.ndarray, List[int], bool]:
        with self._lock:
            action = self._latest_action.copy()
            buttons = list(self._latest_buttons)
            connected = self._connected
        intervened = bool(np.linalg.norm(action[:3]) > self.deadzone or any(buttons))
        return action, buttons, connected and intervened

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)


class PiperSpaceMouseInterventionWrapper:
    """
    hil-serl style intervention wrapper for Piper.

    The wrapper replaces the policy action with a SpaceMouse expert action when
    the human moves the device or presses a gripper button, and exposes the
    last intervention metadata to the actor process.
    """

    def __init__(
        self,
        env,
        action_indices: Optional[Tuple[int, ...]] = None,
        action_scale: float = 2.0,
        deadzone: float = 1e-3,
    ):
        self._env = env
        self._action_indices = action_indices
        self._last_info: Dict[str, np.ndarray | bool | List[int]] = {
            "is_intervention": False,
            "buttons": [0, 0],
        }
        self.expert = SpaceMouseExpert(action_scale=action_scale, deadzone=deadzone)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._env, name)

    def reset(self):
        self._last_info = {"is_intervention": False, "buttons": [0, 0]}
        return self._env.reset()

    def _project_action(self, action: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        projected = np.zeros(target_shape, dtype=np.float32)
        copy_dim = min(projected.shape[0], action.shape[0])
        projected[:copy_dim] = action[:copy_dim]
        if self._action_indices is not None:
            masked = np.zeros_like(projected)
            for idx in self._action_indices:
                if 0 <= idx < projected.shape[0]:
                    masked[idx] = projected[idx]
            projected = masked
        return projected

    def step(self, action: np.ndarray):
        policy_action = np.asarray(action, dtype=np.float32)
        expert_action, buttons, intervened = self.expert.get_action()
        if intervened:
            final_action = self._project_action(expert_action, policy_action.shape)
        else:
            final_action = policy_action

        time_step = self._env.step(final_action)
        self._last_info = {
            "is_intervention": intervened,
            "intervene_action": final_action.copy(),
            "policy_action": policy_action.copy(),
            "buttons": buttons,
        }
        return time_step

    def consume_last_info(self) -> Dict[str, np.ndarray | bool | List[int]]:
        info = dict(self._last_info)
        self._last_info = {"is_intervention": False, "buttons": [0, 0]}
        return info

    def close(self):
        self.expert.close()
        return self._env.close()
