from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

# #region debug-point E:bootstrap-import
def _debug_report(hypothesis_id: str, location: str, msg: str, data=None) -> None:
    _env = Path(__file__).resolve().parent / ".dbg" / "piper-serl-runtime.env"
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


try:
    from serl_piper.distributed import build_launch_config_from_args, launch_local_training
except Exception as exc:
    _debug_report(
        "E",
        "train_piper.py:import",
        "[DEBUG] train entry import failed",
        {"error_type": type(exc).__name__, "error": str(exc)},
    )
    raise
# #endregion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Torch SERL training entry for Piper.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="serl_runs")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--demo_path", nargs="*", default=[])
    parser.add_argument("--demo_batch_ratio", type=float, default=0.5)

    parser.add_argument("--learner_device", type=str, default="cpu")
    parser.add_argument("--actor_device", type=str, default="cpu")
    parser.add_argument("--total_env_steps", type=int, default=20_000)
    parser.add_argument("--updates_per_step", type=int, default=1)
    parser.add_argument("--log_every_steps", type=int, default=200)
    parser.add_argument("--checkpoint_every_steps", type=int, default=2_000)

    parser.add_argument("--num_actors", type=int, default=1)
    parser.add_argument("--random_steps", type=int, default=1_000)
    parser.add_argument("--max_episode_steps", type=int, default=250)
    parser.add_argument("--sync_every_env_steps", type=int, default=100)
    parser.add_argument("--task_name", type=str, default="piper_push")
    parser.add_argument("--action_repeat", type=int, default=2)
    parser.add_argument("--frame_stack", type=int, default=3)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--visualize", action="store_true", default=False)
    parser.add_argument("--enable_spacemouse_expert", action="store_true", default=False)
    parser.add_argument("--spacemouse_action_scale", type=float, default=2.0)
    parser.add_argument("--spacemouse_deadzone", type=float, default=1e-3)

    parser.add_argument("--replay_capacity", type=int, default=100_000)
    parser.add_argument("--min_replay_size", type=int, default=1_000)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--feature_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--alpha_lr", type=float, default=3e-4)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--init_temperature", type=float, default=0.1)
    parser.add_argument("--target_entropy_scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # #region debug-point A:entry-main
    _debug_report(
        "A",
        "train_piper.py:main",
        "[DEBUG] train entry parsed args",
        {
            "seed": args.seed,
            "learner_device": args.learner_device,
            "actor_device": args.actor_device,
            "num_actors": args.num_actors,
            "total_env_steps": args.total_env_steps,
        },
    )
    # #endregion
    config = build_launch_config_from_args(args)
    final_path = launch_local_training(config)
    print(f"Training finished, final checkpoint saved to: {final_path}")


if __name__ == "__main__":
    main()
