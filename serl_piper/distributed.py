from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle as pkl
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Tuple
import urllib.request

import numpy as np
import torch

from .agent import SACLearner, SACLearnerConfig
from .replay import AsyncReplayBuffer, AsyncReplayIterator, ReplayBufferConfig, concat_batches


# #region debug-point A:runtime-report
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
class ActorConfig:
    num_actors: int = 1
    random_steps: int = 1_000
    max_episode_steps: int = 250
    sync_every_env_steps: int = 100
    queue_timeout_s: float = 1.0
    action_repeat: int = 2
    frame_stack: int = 3
    image_size: int = 256
    visualize: bool = False
    task_name: str = "piper_push"
    intervention_keys: Tuple[str, ...] = ("is_demo", "is_intervention", "intervene")
    enable_spacemouse_expert: bool = False
    spacemouse_action_scale: float = 2.0
    spacemouse_deadzone: float = 1e-3


@dataclass
class LaunchConfig:
    learner_device: str = "cpu"
    actor_device: str = "cpu"
    total_env_steps: int = 20_000
    updates_per_step: int = 1
    log_every_steps: int = 200
    checkpoint_every_steps: int = 2_000
    output_dir: str = "serl_runs"
    resume_path: str = ""
    demo_paths: Tuple[str, ...] = ()
    demo_batch_ratio: float = 0.5
    seed: int = 0
    actor: ActorConfig = field(default_factory=ActorConfig)
    replay: ReplayBufferConfig = field(default_factory=ReplayBufferConfig)
    learner: SACLearnerConfig = field(default_factory=SACLearnerConfig)


def _drain_latest_weights(weight_queue: "mp.Queue[Dict]") -> Dict | None:
    latest = None
    while True:
        try:
            latest = weight_queue.get_nowait()
        except queue.Empty:
            return latest


def _make_env(actor_cfg: ActorConfig, seed: int):
    import piper.env as piper_env

    return piper_env.make(
        task_name=actor_cfg.task_name,
        seed=seed,
        action_repeat=actor_cfg.action_repeat,
        size=(actor_cfg.image_size, actor_cfg.image_size),
        visualize=actor_cfg.visualize,
        frame_stack=actor_cfg.frame_stack,
        enable_spacemouse_expert=actor_cfg.enable_spacemouse_expert,
        spacemouse_action_scale=actor_cfg.spacemouse_action_scale,
        spacemouse_deadzone=actor_cfg.spacemouse_deadzone,
    )


def _transition_from_step(
    observation,
    action,
    next_time_step,
    *,
    is_demo: bool = False,
) -> Dict[str, np.ndarray]:
    return {
        "observation": np.asarray(observation, dtype=np.uint8),
        "action": np.asarray(action, dtype=np.float32),
        "reward": np.asarray([next_time_step.reward], dtype=np.float32),
        "discount": np.asarray([next_time_step.discount], dtype=np.float32),
        "next_observation": np.asarray(next_time_step.observation, dtype=np.uint8),
        "done": np.asarray([1.0 if next_time_step.last() else 0.0], dtype=np.float32),
        "is_demo": np.asarray([1.0 if is_demo else 0.0], dtype=np.float32),
    }


def _normalize_transition(transition: Dict) -> Dict[str, np.ndarray]:
    if "observation" in transition:
        normalized = dict(transition)
        if "is_demo" not in normalized:
            normalized["is_demo"] = np.asarray([1.0], dtype=np.float32)
        return normalized

    # hil-serl / gym-style transition naming
    observations = transition.get("observations")
    next_observations = transition.get("next_observations")
    actions = transition.get("actions")
    rewards = transition.get("rewards", transition.get("reward", 0.0))
    dones = transition.get("dones", transition.get("done", False))
    masks = transition.get("masks")
    if masks is None:
        discount = transition.get("discount", 1.0)
    else:
        discount = masks

    return {
        "observation": np.asarray(observations, dtype=np.uint8),
        "action": np.asarray(actions, dtype=np.float32),
        "reward": np.asarray([np.asarray(rewards).item()], dtype=np.float32),
        "discount": np.asarray([np.asarray(discount).item()], dtype=np.float32),
        "next_observation": np.asarray(next_observations, dtype=np.uint8),
        "done": np.asarray([float(np.asarray(dones).item())], dtype=np.float32),
        "is_demo": np.asarray([1.0], dtype=np.float32),
    }


def _is_demo_transition(transition: Dict, intervention_keys: Iterable[str]) -> bool:
    for key in intervention_keys:
        value = transition.get(key)
        if value is None:
            continue
        if isinstance(value, np.ndarray):
            return bool(np.any(value))
        return bool(value)
    return False


def _load_demo_transitions(paths: Iterable[str], demo_replay: AsyncReplayBuffer) -> int:
    inserted = 0
    for path in paths:
        if str(path).lower().endswith(".npz"):
            arrays = np.load(path)
            if "next_observations" in arrays and "discounts" in arrays:
                num_items = len(arrays["actions"])
                for index in range(num_items):
                    transition = {
                        "observation": arrays["observations"][index],
                        "action": arrays["actions"][index],
                        "reward": [arrays["rewards"][index]],
                        "next_observation": arrays["next_observations"][index],
                        "discount": [arrays["discounts"][index]],
                        "done": [arrays["dones"][index] if "dones" in arrays else 0.0],
                        "is_demo": [arrays["is_demo"][index] if "is_demo" in arrays else 1.0],
                    }
                    demo_replay.enqueue(_normalize_transition(transition))
                    inserted += 1
                continue

            if "observation" in arrays and "action" in arrays and "discount" in arrays:
                num_steps = len(arrays["action"]) - 1
                for index in range(1, num_steps + 1):
                    transition = {
                        "observation": arrays["observation"][index - 1],
                        "action": arrays["action"][index],
                        "reward": [arrays["reward"][index]],
                        "next_observation": arrays["observation"][index],
                        "discount": [arrays["discount"][index]],
                        "done": [float(np.asarray(arrays["discount"][index]).item() == 0.0)],
                        "is_demo": [1.0],
                    }
                    demo_replay.enqueue(_normalize_transition(transition))
                    inserted += 1
                continue
            continue

        with open(path, "rb") as file:
            transitions = pkl.load(file)
        for transition in transitions:
            demo_replay.enqueue(_normalize_transition(transition))
            inserted += 1
    return inserted


def _actor_main(
    actor_id: int,
    actor_cfg: ActorConfig,
    learner_cfg: SACLearnerConfig,
    obs_shape: Tuple[int, ...],
    action_shape: Tuple[int, ...],
    online_queue: "mp.Queue[Dict]",
    demo_queue: "mp.Queue[Dict]",
    metric_queue: "mp.Queue[Dict]",
    weight_queue: "mp.Queue[Dict]",
    stop_event: "mp.Event",
    seed: int,
    actor_device: str,
) -> None:
    # #region debug-point C:actor-start
    _debug_report(
        "C",
        "distributed.py:_actor_main:start",
        "[DEBUG] actor process boot",
        {"actor_id": actor_id, "seed": seed + actor_id, "device": actor_device},
    )
    # #endregion
    np.random.seed(seed + actor_id)
    torch.manual_seed(seed + actor_id)
    env = _make_env(actor_cfg, seed + actor_id)
    learner = SACLearner(obs_shape, action_shape, torch.device(actor_device), learner_cfg)

    pending_weights = None
    while pending_weights is None:
        pending_weights = weight_queue.get()
    # #region debug-point C:actor-first-weights
    _debug_report(
        "C",
        "distributed.py:_actor_main:first_weights",
        "[DEBUG] actor received initial weights",
        {"actor_id": actor_id},
    )
    # #endregion
    learner.load_state_dict(pending_weights)

    env_steps = 0
    episodes = 0
    episode_return = 0.0
    time_step = env.reset()
    observation = time_step.observation
    episode_step = 0

    try:
        while not stop_event.is_set():
            latest_weights = _drain_latest_weights(weight_queue)
            if latest_weights is not None:
                learner.load_state_dict(latest_weights)

            if env_steps < actor_cfg.random_steps:
                action = np.random.uniform(-1.0, 1.0, size=action_shape).astype(np.float32)
            else:
                action = learner.act(observation, deterministic=False)

            next_time_step = env.step(action)
            expert_info = {}
            if hasattr(env, "consume_last_info"):
                expert_info = env.consume_last_info()
            executed_action = np.asarray(expert_info.get("intervene_action", action), dtype=np.float32)
            is_demo = bool(expert_info.get("is_intervention", False))
            transition = _transition_from_step(
                observation,
                executed_action,
                next_time_step,
                is_demo=is_demo,
            )

            try:
                target_queue = demo_queue if _is_demo_transition(transition, actor_cfg.intervention_keys) else online_queue
                target_queue.put(transition, timeout=actor_cfg.queue_timeout_s)
                # #region debug-point B:actor-enqueue
                if env_steps < 3:
                    _debug_report(
                        "B",
                        "distributed.py:_actor_main:enqueue",
                        "[DEBUG] actor enqueued transition",
                        {
                            "actor_id": actor_id,
                            "env_steps": env_steps,
                            "queue_timeout_s": actor_cfg.queue_timeout_s,
                            "stream": "demo" if target_queue is demo_queue else "online",
                        },
                    )
                # #endregion
            except queue.Full:
                # #region debug-point B:actor-queue-full
                _debug_report(
                    "B",
                    "distributed.py:_actor_main:queue_full",
                    "[DEBUG] actor transition queue full",
                    {"actor_id": actor_id, "env_steps": env_steps},
                )
                # #endregion
                pass

            env_steps += 1
            episode_step += 1
            episode_return += float(next_time_step.reward)
            observation = next_time_step.observation

            reached_limit = episode_step >= actor_cfg.max_episode_steps
            if next_time_step.last() or reached_limit:
                episodes += 1
                metric_queue.put(
                    {
                        "actor_id": actor_id,
                        "episodes": episodes,
                        "actor_env_steps": env_steps,
                        "episode_return": episode_return,
                    }
                )
                time_step = env.reset()
                observation = time_step.observation
                episode_return = 0.0
                episode_step = 0
    finally:
        env.close()


def _broadcast_weights(weight_queues, payload: Dict) -> None:
    for weight_queue in weight_queues:
        try:
            while True:
                weight_queue.get_nowait()
        except queue.Empty:
            pass
        weight_queue.put(payload)


def launch_local_training(config: LaunchConfig) -> Path:
    # #region debug-point A:learner-launch
    _debug_report(
        "A",
        "distributed.py:launch_local_training:start",
        "[DEBUG] learner launch start",
        {
            "learner_device": config.learner_device,
            "actor_device": config.actor_device,
            "num_actors": config.actor.num_actors,
            "total_env_steps": config.total_env_steps,
        },
    )
    # #endregion
    env = _make_env(config.actor, config.seed)
    obs_shape = tuple(env.observation_spec().shape)
    action_shape = tuple(env.action_spec().shape)
    env.close()

    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    online_replay = AsyncReplayBuffer(obs_shape, action_shape, config.replay)
    demo_replay = AsyncReplayBuffer(obs_shape, action_shape, config.replay)
    learner = SACLearner(obs_shape, action_shape, torch.device(config.learner_device), config.learner)
    if config.resume_path:
        payload = torch.load(config.resume_path, map_location=config.learner_device)
        learner.load_state_dict(payload["learner"])
    if config.demo_paths:
        loaded_demo = _load_demo_transitions(config.demo_paths, demo_replay)
        _debug_report(
            "B",
            "distributed.py:launch_local_training:load_demo",
            "[DEBUG] learner preloaded demo transitions",
            {"num_demo_transitions": loaded_demo},
        )

    ctx = mp.get_context("spawn")
    online_transition_queue: "mp.Queue[Dict]" = ctx.Queue(maxsize=20_000)
    demo_transition_queue: "mp.Queue[Dict]" = ctx.Queue(maxsize=20_000)
    metric_queue: "mp.Queue[Dict]" = ctx.Queue(maxsize=1_000)
    stop_event = ctx.Event()
    weight_queues = [ctx.Queue(maxsize=1) for _ in range(config.actor.num_actors)]

    actor_processes = []
    initial_weights = learner.state_dict()
    for actor_id in range(config.actor.num_actors):
        weight_queues[actor_id].put(initial_weights)
        proc = ctx.Process(
            target=_actor_main,
            args=(
                actor_id,
                config.actor,
                config.learner,
                obs_shape,
                action_shape,
                online_transition_queue,
                demo_transition_queue,
                metric_queue,
                weight_queues[actor_id],
                stop_event,
                config.seed,
                config.actor_device,
            ),
            daemon=False,
        )
        proc.start()
        actor_processes.append(proc)
        # #region debug-point C:actor-process-started
        _debug_report(
            "C",
            "distributed.py:launch_local_training:proc_start",
            "[DEBUG] actor process started",
            {"actor_id": actor_id, "pid": proc.pid},
        )
        # #endregion

    last_log = 0
    last_ckpt = 0
    last_sync = 0
    env_steps = 0
    latest_actor_metrics: Dict[int, Dict] = {}
    latest_train_metrics: Dict[str, float] = {}
    learner_device = torch.device(config.learner_device)
    online_batch_size = max(1, int(round(config.replay.batch_size * (1.0 - config.demo_batch_ratio))))
    demo_batch_size = max(0, config.replay.batch_size - online_batch_size)
    online_iterator = AsyncReplayIterator(
        online_replay,
        device=learner_device,
        batch_size=online_batch_size,
        min_size=max(config.replay.min_size, online_batch_size),
    )
    demo_iterator = None
    if demo_batch_size > 0:
        demo_iterator = AsyncReplayIterator(
            demo_replay,
            device=learner_device,
            batch_size=demo_batch_size,
            min_size=max(1, demo_batch_size),
        )

    try:
        while env_steps < config.total_env_steps:
            consumed = 0
            remaining_steps = config.total_env_steps - env_steps
            while consumed < min(1024, remaining_steps):
                try:
                    transition = online_transition_queue.get(timeout=0.05)
                except queue.Empty:
                    transition = None
                if transition is not None:
                    online_replay.enqueue(transition)
                    env_steps += 1
                    consumed += 1
                try:
                    demo_transition = demo_transition_queue.get_nowait()
                except queue.Empty:
                    demo_transition = None
                if demo_transition is not None:
                    demo_replay.enqueue(demo_transition)
                if transition is None and demo_transition is None:
                    break

            while True:
                try:
                    payload = metric_queue.get_nowait()
                except queue.Empty:
                    break
                latest_actor_metrics[payload["actor_id"]] = payload

            if len(online_replay) >= max(config.replay.min_size, online_batch_size):
                max_updates = max(1, config.updates_per_step * max(consumed, 1))
                max_updates = min(max_updates, max(1, remaining_steps))
                for _ in range(max_updates):
                    online_batch = next(online_iterator)
                    if demo_iterator is not None and len(demo_replay) >= max(1, demo_batch_size):
                        demo_batch = next(demo_iterator)
                        batch = concat_batches(online_batch, demo_batch, dim=0)
                    else:
                        batch = online_batch
                    latest_train_metrics = learner.update(batch)
                    # #region debug-point D:learner-update
                    if int(latest_train_metrics.get("train_step", 0)) <= 3:
                        _debug_report(
                            "D",
                            "distributed.py:launch_local_training:update",
                            "[DEBUG] learner completed update",
                            {
                                "train_step": latest_train_metrics.get("train_step", 0),
                                "critic_loss": latest_train_metrics.get("critic_loss", 0.0),
                                "actor_loss": latest_train_metrics.get("actor_loss", 0.0),
                            },
                        )
                    # #endregion

            if env_steps - last_sync >= config.actor.sync_every_env_steps:
                _broadcast_weights(weight_queues, learner.state_dict())
                # #region debug-point D:weight-broadcast
                _debug_report(
                    "D",
                    "distributed.py:launch_local_training:broadcast",
                    "[DEBUG] learner broadcasted weights",
                    {"env_steps": env_steps, "num_actors": config.actor.num_actors},
                )
                # #endregion
                last_sync = env_steps

            if env_steps - last_log >= config.log_every_steps:
                online_stats = online_replay.stats()
                demo_stats = demo_replay.stats()
                actor_return = 0.0
                if latest_actor_metrics:
                    actor_return = float(np.mean([m["episode_return"] for m in latest_actor_metrics.values()]))
                print(
                    f"[learner] env_steps={env_steps} "
                    f"online={int(online_stats['replay_size'])}/{int(online_stats['replay_capacity'])} "
                    f"demo={int(demo_stats['replay_size'])}/{int(demo_stats['replay_capacity'])} "
                    f"avg_actor_return={actor_return:.3f} "
                    f"critic_loss={latest_train_metrics.get('critic_loss', 0.0):.4f} "
                    f"actor_loss={latest_train_metrics.get('actor_loss', 0.0):.4f} "
                    f"alpha={latest_train_metrics.get('alpha', 0.0):.4f}"
                )
                last_log = env_steps

            if env_steps - last_ckpt >= config.checkpoint_every_steps:
                checkpoint_path = output_dir / f"checkpoint_{env_steps}.pt"
                torch.save(
                    {
                        "learner": learner.state_dict(),
                        "env_steps": env_steps,
                        "obs_shape": obs_shape,
                        "action_shape": action_shape,
                    },
                    checkpoint_path,
                )
                last_ckpt = env_steps
    finally:
        stop_event.set()
        _broadcast_weights(weight_queues, learner.state_dict())
        for proc in actor_processes:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)
            proc.close()
        for queue_obj in [online_transition_queue, demo_transition_queue, metric_queue, *weight_queues]:
            queue_obj.close()
            queue_obj.join_thread()
        online_replay.close()
        demo_replay.close()

    final_path = output_dir / "checkpoint_final.pt"
    torch.save(
        {
            "learner": learner.state_dict(),
            "env_steps": env_steps,
            "obs_shape": obs_shape,
            "action_shape": action_shape,
        },
        final_path,
    )
    return final_path


def build_launch_config_from_args(args: argparse.Namespace) -> LaunchConfig:
    actor_cfg = ActorConfig(
        num_actors=args.num_actors,
        random_steps=args.random_steps,
        max_episode_steps=args.max_episode_steps,
        sync_every_env_steps=args.sync_every_env_steps,
        action_repeat=args.action_repeat,
        frame_stack=args.frame_stack,
        image_size=args.image_size,
        visualize=args.visualize,
        task_name=args.task_name,
        enable_spacemouse_expert=args.enable_spacemouse_expert,
        spacemouse_action_scale=args.spacemouse_action_scale,
        spacemouse_deadzone=args.spacemouse_deadzone,
    )
    replay_cfg = ReplayBufferConfig(
        capacity=args.replay_capacity,
        batch_size=args.batch_size,
        warmup_steps=args.random_steps,
        min_size=args.min_replay_size,
    )
    learner_cfg = SACLearnerConfig(
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=args.alpha_lr,
        discount=args.discount,
        tau=args.tau,
        init_temperature=args.init_temperature,
        target_entropy_scale=args.target_entropy_scale,
    )
    return LaunchConfig(
        learner_device=args.learner_device,
        actor_device=args.actor_device,
        total_env_steps=args.total_env_steps,
        updates_per_step=args.updates_per_step,
        log_every_steps=args.log_every_steps,
        checkpoint_every_steps=args.checkpoint_every_steps,
        output_dir=args.output_dir,
        resume_path=args.resume,
        demo_paths=tuple(args.demo_path),
        demo_batch_ratio=args.demo_batch_ratio,
        seed=args.seed,
        actor=actor_cfg,
        replay=replay_cfg,
        learner=learner_cfg,
    )
