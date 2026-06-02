from __future__ import annotations

import argparse
import datetime
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from dm_env import StepType, TimeStep as DMTimeStep, specs
from tqdm import tqdm

from replay_buffer import ReplayBufferStorage, load_episode


class PiperCollectEnv:
    def __init__(self, factor=1000, img_height=256, img_width=256):
        self.factor = factor
        self.IMG_HEIGHT = img_height
        self.IMG_WIDTH = img_width
        
        self.X, self.Y, self.Z = 300614, -12185, 282341
        self.RX, self.RY, self.RZ = -179351, 23933, 177934
        self.joint_6 = 80000
        
        self.robot_cam = None
        self.piper_arm = None
        self.frames_queue = deque(maxlen=3)
        self._lock = threading.Lock()
        self._latest_frame = None
        self._running = True
        self._obs_spec = None
        self._act_spec = None
        
        self._reward = 0.0
        self._step_count = 0

    def _init_replay_storage(self):
        stacked_channels = 3 * 3
        self._obs_spec = specs.BoundedArray(
            shape=(stacked_channels, self.IMG_HEIGHT, self.IMG_WIDTH),
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name="observation",
        )
        self._act_spec = specs.BoundedArray(
            shape=(4,),
            dtype=np.float32,
            minimum=-1.0,
            maximum=1.0,
            name="action",
        )

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._act_spec

    def init_hardware(self):
        from piper.robot import PiperRobot
        from piper_sdk import C_PiperInterface_V2
        
        print("\n正在初始化相机...")
        self.robot_cam = PiperRobot(
            camera_width=self.IMG_WIDTH,
            camera_height=self.IMG_HEIGHT,
            connect_robot=False,
        )
        print("[INFO] 相机初始化成功")
        
        print("正在初始化机械臂...")
        self.piper_arm = C_PiperInterface_V2("can0")
        self.piper_arm.ConnectPort()
        while not self.piper_arm.EnablePiper():
            time.sleep(0.01)
        
        self.piper_arm.MotionCtrl_2(0x01, 0x00, 100, 0x00)
        self.piper_arm.EndPoseCtrl(self.X, self.Y, self.Z, self.RX, self.RY, self.RZ)
        self.piper_arm.GripperCtrl(abs(self.joint_6), 1000, 0x01, 0)
        print("[INFO] 机械臂初始化成功")
        
        self._init_replay_storage()
        
        threading.Thread(target=self._image_thread, daemon=True).start()
        time.sleep(0.5)

    def _image_thread(self):
        while self._running:
            try:
                frame = self.robot_cam.get_camera_image()
                if frame is not None:
                    frame = cv2.resize(frame, (self.IMG_WIDTH, self.IMG_HEIGHT), interpolation=cv2.INTER_AREA)
                    with self._lock:
                        self.frames_queue.append(frame)
                        self._latest_frame = frame.copy()
            except Exception as e:
                print(f"[WARN] 图像采集异常: {e}")
            time.sleep(0.002)

    def _get_stacked_obs(self):
        with self._lock:
            frames = list(self.frames_queue)
        
        while len(frames) < 3:
            frames.append(frames[0] if frames else np.zeros((self.IMG_HEIGHT, self.IMG_WIDTH, 3), dtype=np.uint8))
        
        stacked = np.concatenate(frames, axis=-1)
        stacked = np.transpose(stacked, (2, 0, 1))
        
        if self._obs_spec.dtype == np.uint8:
            return stacked.astype(np.uint8)
        return (stacked.astype(np.float32) / 255.0)

    def _apply_action(self, state_x, state_y, state_z, gripper_btn_0, gripper_btn_1):
        # state_x_clip = np.clip(state_x * 40.0, -20.0, 20.0)
        # state_y_clip = np.clip(state_y * 40.0, -20.0, 20.0)
        # state_z_clip = np.clip(state_z * 40.0, -20.0, 20.0)
        
        self.X += round(state_x * self.factor)
        self.Y += round(state_y * self.factor)
        self.Z += round(state_z * self.factor)
        
        if gripper_btn_0:
            self.joint_6 = 80000
        elif gripper_btn_1:
            self.joint_6 = 0
        
        self.piper_arm.EndPoseCtrl(self.X, self.Y, self.Z, self.RX, self.RY, self.RZ)
        self.piper_arm.GripperCtrl(abs(self.joint_6), 1000, 0x01, 0)

    def _get_action_for_buffer(self, state_x, state_y, state_z, gripper_raw):
        dx = np.clip(state_x * 40.0, -20.0, 20.0) / 20.0
        dy = np.clip(state_y * 40.0, -20.0, 20.0) / 20.0
        dz = np.clip(state_z * 40.0, -20.0, 20.0) / 20.0
        dg = 1.0 if gripper_raw > 40000 else -1.0
        
        action = np.zeros(self._act_spec.shape, dtype=self._act_spec.dtype)
        if self._act_spec.shape[0] >= 3:
            action[0:3] = [dx, dy, dz]
        if self._act_spec.shape[0] >= 7:
            action[6] = dg
        elif self._act_spec.shape[0] == 4:
            action[3] = dg
        
        return action

    def reset(self):
        self.X, self.Y, self.Z = 300614, -12185, 282341
        self.joint_6 = 80000
        self.piper_arm.EndPoseCtrl(self.X, self.Y, self.Z, self.RX, self.RY, self.RZ)
        self.piper_arm.GripperCtrl(abs(self.joint_6), 1000, 0x01, 0)
        
        self.frames_queue.clear()
        for _ in range(3):
            frame = self.robot_cam.get_camera_image()
            if frame is not None:
                self.frames_queue.append(frame)
        
        self._reward = 0.0
        self._step_count = 0
        
        obs = self._get_stacked_obs()
        return DMTimeStep(
            step_type=StepType.FIRST,
            reward=None,
            discount=None,
            observation=obs
        )

    def step(self, state, reward=0.0):
        self._apply_action(state.x, state.y, state.z, state.buttons[0], state.buttons[1])
        
        new_frame = self.robot_cam.get_camera_image()
        if new_frame is not None:
            self.frames_queue.append(new_frame)
        
        obs = self._get_stacked_obs()
        self._reward = reward
        self._step_count += 1
        
        return DMTimeStep(
            step_type=StepType.MID,
            reward=np.float32(self._reward),
            discount=np.float32(1.0),
            observation=obs
        )

    def step_last(self, state):
        self._apply_action(state.x, state.y, state.z, state.buttons[0], state.buttons[1])
        
        new_frame = self.robot_cam.get_camera_image()
        if new_frame is not None:
            self.frames_queue.append(new_frame)
        
        obs = self._get_stacked_obs()
        
        return DMTimeStep(
            step_type=StepType.LAST,
            reward=np.float32(0.0),
            discount=np.float32(0.0),
            observation=obs
        )

    def get_latest_frame(self):
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def close(self):
        self._running = False
        time.sleep(0.3)
        if self.piper_arm is not None:
            self.piper_arm.EmergencyStop()
            self.piper_arm.DisconnectPort()
        if self.robot_cam is not None:
            self.robot_cam.close()


class TimeStepWithAction:
    def __init__(self, observation, action, reward, discount, step_type):
        self.observation = observation
        self.action = action
        self.reward = reward
        self.discount = discount
        self.step_type = step_type
        self.first = (step_type == StepType.FIRST)
        self.is_last = (step_type == StepType.LAST)

    def last(self):
        return self.is_last

    def __getitem__(self, key):
        if isinstance(key, str):
            return getattr(self, key)
        raise KeyError(f"Invalid key: {key}")


@dataclass
class CollectConfig:
    exp_name: str = "piper_push"
    num_episodes: Optional[int] = None
    successes_needed: Optional[int] = None
    max_steps: int = 200
    episode_sleep: float = 2.0
    reward_on_success: float = 10.0
    camera_width: int = 256
    camera_height: int = 256
    factor: int = 1000
    buffer_dir: Path = Path("buffer")
    export_dir: Path = Path("demo_data")
    export_name: Optional[str] = None
    export_format: str = "both"
    show_camera: bool = True

class SimpleSpacemouseCollect:
    def __init__(self, config: CollectConfig):
        self.config = config
        print("=" * 60)
        print("     Piper 3D鼠标数据收集工具 (CLI版)")
        print("=" * 60)

        self.IMG_HEIGHT = int(config.camera_height)
        self.IMG_WIDTH = int(config.camera_width)

        self._buffer_dir = config.buffer_dir
        self._export_dir = config.export_dir
        self.replay_storage = None
        self.data_buffer: List[Dict[str, np.ndarray]] = []
        self.successful_transitions: List[Dict[str, np.ndarray | float | bool | Dict]] = []

        self.env = PiperCollectEnv(
            factor=config.factor,
            img_height=self.IMG_HEIGHT,
            img_width=self.IMG_WIDTH,
        )

        self.episode = 0
        self.successes = 0
        self.episode_step = 0
        self._global_step = 0

    def _init_replay_storage(self):
        print(f"\n[Buffer] 数据将保存至: {self._buffer_dir.resolve()}")
        
        data_specs = (
            self.env.observation_spec(),
            self.env.action_spec(),
            specs.Array((), np.float32, 'reward'),
            specs.Array((), np.float32, 'discount')
        )
        
        self.replay_storage = ReplayBufferStorage(data_specs, self._buffer_dir)
        
        print(f"[Buffer] Observation: {self.env.observation_spec().shape}, {self.env.observation_spec().dtype}")
        print(f"[Buffer] Action: {self.env.action_spec().shape}, {self.env.action_spec().dtype}")
        print("[INFO] ReplayBuffer初始化完成")

    def _target_episodes(self) -> Optional[int]:
        if self.config.successes_needed is not None:
            return None
        if self.config.num_episodes is not None:
            return int(self.config.num_episodes)
        return 5

    def _should_continue(self) -> bool:
        if self.config.successes_needed is not None:
            return self.successes < int(self.config.successes_needed)
        target_episodes = self._target_episodes()
        return self.episode < int(target_episodes)

    def _build_export_prefix(self) -> str:
        if self.config.export_name:
            return self.config.export_name
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if self.config.successes_needed is not None:
            suffix = f"{self.config.successes_needed}_demos"
        else:
            suffix = f"{self.episode}_episodes"
        return f"{self.config.exp_name}_{suffix}_{timestamp}"

    def _save_pkl(self, export_prefix: str) -> Optional[Path]:
        if not self.successful_transitions:
            print("[WARN] 没有成功 demo，跳过 PKL 导出")
            return None
        self._export_dir.mkdir(parents=True, exist_ok=True)
        file_path = self._export_dir / f"{export_prefix}.pkl"
        import pickle as pkl

        with open(file_path, "wb") as handle:
            pkl.dump(self.successful_transitions, handle)
        print(f"[INFO] 成功 demo PKL 已保存: {file_path.resolve()}")
        return file_path

    def collect(self) -> None:
        self.env.init_hardware()
        self._init_replay_storage()

        if self.config.show_camera:
            cv2.namedWindow("Data Collection", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Data Collection", 640, 480)

        print("\n" + "=" * 60)
        print("控制说明:")
        print("  3D鼠标移动: 控制机械臂X/Y/Z")
        print("  按钮0: 夹爪打开 | 按钮1: 夹爪关闭")
        print(f"  空格: 记录成功并结束当前 episode (reward={self.config.reward_on_success})")
        print("  Q: 退出并保存")
        print("=" * 60)

        progress_total = self.config.successes_needed or self._target_episodes()
        pbar = tqdm(total=progress_total, desc="收集进度", unit="ep")

        try:
            import pyspacemouse

            with pyspacemouse.open() as device:
                while self._should_continue():
                    time_step = self.env.reset()

                    zero_action = np.zeros(self.env.action_spec().shape, dtype=self.env.action_spec().dtype)
                    ts_init = TimeStepWithAction(
                        observation=time_step.observation,
                        action=zero_action,
                        reward=np.float32(0.0),
                        discount=np.float32(1.0),
                        step_type=StepType.FIRST
                    )
                    self.replay_storage.add(ts_init)

                    self.episode_step = 0
                    episode_reward = 0.0
                    episode_success = False
                    trajectory_transitions: List[Dict[str, np.ndarray | float | bool | Dict]] = []

                    episode_label = self.successes + 1 if self.config.successes_needed is not None else self.episode + 1
                    print(f"\n[EP] Episode {self.episode + 1} 开始 | 目标计数: {episode_label}")

                    for step in range(self.config.max_steps):
                        previous_observation = time_step.observation
                        state = device.read()

                        current_reward = 0.0
                        episode_ended_early = False
                        frame = self.env.get_latest_frame()
                        if self.config.show_camera and frame is not None:
                            display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                            cv2.putText(
                                display,
                                f"Ep:{self.episode + 1} Step:{step + 1}/{self.config.max_steps}",
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 255, 0),
                                2,
                            )
                            cv2.putText(
                                display,
                                f"Success:{self.successes} Buffer:{len(self.replay_storage)}",
                                (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (255, 255, 0),
                                2,
                            )
                            cv2.imshow("Data Collection", display)

                        key = cv2.waitKey(1) & 0xFF if self.config.show_camera else -1
                        if key == ord(' '):
                            current_reward = float(self.config.reward_on_success)
                            print(
                                f"[成功] Ep{self.episode + 1} Step{step + 1} | "
                                f"+{self.config.reward_on_success:.1f} | 结束 episode"
                            )
                            episode_ended_early = True
                            episode_success = True
                        elif key == ord('q'):
                            print("\n用户终止收集，正在保存数据...")
                            return

                        gripper_raw = 80000 if state.buttons[0] else 0 if state.buttons[1] else self.env.joint_6
                        action = self.env._get_action_for_buffer(state.x, state.y, state.z, gripper_raw)

                        if episode_ended_early:
                            ts_last = self.env.step_last(state)
                            ts_final = TimeStepWithAction(
                                observation=ts_last.observation,
                                action=action,
                                reward=np.float32(current_reward),
                                discount=np.float32(0.0),
                                step_type=StepType.LAST
                            )
                            self.replay_storage.add(ts_final)
                            trajectory_transitions.append(
                                {
                                    "observations": previous_observation,
                                    "actions": action.copy(),
                                    "next_observations": ts_last.observation,
                                    "rewards": np.float32(current_reward),
                                    "masks": np.float32(0.0),
                                    "dones": True,
                                    "infos": {
                                        "succeed": True,
                                        "step": step,
                                        "episode": self.episode,
                                    },
                                }
                            )
                            episode_reward += current_reward
                            self.episode_step += 1
                            self._global_step += 1
                            break
                        
                        time_step = self.env.step(state, reward=current_reward)
                        episode_reward += current_reward
                        
                        ts = TimeStepWithAction(
                            observation=time_step.observation,
                            action=action,
                            reward=np.float32(time_step.reward),
                            discount=np.float32(time_step.discount),
                            step_type=time_step.step_type
                        )
                        
                        self.replay_storage.add(ts)

                        self.data_buffer.append({
                            'observation': ts.observation,
                            'action': action,
                            'reward': current_reward
                        })
                        trajectory_transitions.append(
                            {
                                "observations": previous_observation,
                                "actions": action.copy(),
                                "next_observations": ts.observation,
                                "rewards": np.float32(current_reward),
                                "masks": np.float32(1.0),
                                "dones": False,
                                "infos": {
                                    "succeed": False,
                                    "step": step,
                                    "episode": self.episode,
                                },
                            }
                        )

                        self.episode_step += 1
                        self._global_step += 1

                        time.sleep(0.01)

                    if not episode_success:
                        state = device.read()
                        ts_last = self.env.step_last(state)
                        gripper_raw = 80000 if state.buttons[0] else 0 if state.buttons[1] else self.env.joint_6
                        action = self.env._get_action_for_buffer(state.x, state.y, state.z, gripper_raw)

                        ts_final = TimeStepWithAction(
                            observation=ts_last.observation,
                            action=action,
                            reward=np.float32(0.0),
                            discount=np.float32(0.0),
                            step_type=StepType.LAST
                        )
                        self.replay_storage.add(ts_final)
                        trajectory_transitions.append(
                            {
                                "observations": time_step.observation,
                                "actions": action.copy(),
                                "next_observations": ts_last.observation,
                                "rewards": np.float32(0.0),
                                "masks": np.float32(0.0),
                                "dones": True,
                                "infos": {
                                    "succeed": False,
                                    "step": self.config.max_steps,
                                    "episode": self.episode,
                                },
                            }
                        )

                    if episode_success:
                        self.successes += 1
                        self.successful_transitions.extend(trajectory_transitions)
                        if self.config.successes_needed is not None:
                            pbar.update(1)
                    elif self.config.successes_needed is None:
                        pbar.update(1)

                    if self.config.successes_needed is not None:
                        pbar.set_description(f"成功 demo: {self.successes}/{self.config.successes_needed}")
                    else:
                        pbar.set_description(f"已采集 episode: {self.episode + 1}")

                    print(
                        f"\n[INFO] Episode {self.episode + 1} 完成 | "
                        f"Success: {episode_success} | Reward: {episode_reward:.1f} | "
                        f"Buffer: {len(self.replay_storage)}"
                    )

                    self.env.X, self.env.Y, self.env.Z = 300614, -12185, 282341
                    self.env.piper_arm.EndPoseCtrl(self.env.X, self.env.Y, self.env.Z, self.env.RX, self.env.RY, self.env.RZ)
                    self.env.joint_6 = 80000
                    self.env.piper_arm.GripperCtrl(abs(self.env.joint_6), 1000, 0x01, 0)

                    print(f"请重新摆放物体... 休眠 {self.config.episode_sleep}s")
                    time.sleep(self.config.episode_sleep)

                    self.episode += 1

        except ImportError:
            print("[ERROR] pyspacemouse未安装，请执行 pip install pyspacemouse")
        except KeyboardInterrupt:
            print("\n用户中断收集")
        finally:
            pbar.close()
            self.env.close()
            if self.config.show_camera:
                cv2.destroyAllWindows()
            export_prefix = self._build_export_prefix()
            if self.config.export_format in ("npz", "both"):
                self.save_npz(export_prefix)
            if self.config.export_format in ("pkl", "both"):
                self._save_pkl(export_prefix)

            print(f"\n[INFO] 收集完成！Buffer总有效步数: {len(self.replay_storage)}")
            print(f"[INFO] 成功 demo 数量: {self.successes}")
            print(f"[INFO] Buffer文件位置: {self._buffer_dir.resolve()}")

    def save_npz(self, export_prefix: str = "spacemouse_backup"):
        episode_files = sorted(self._buffer_dir.glob("*.npz"))
        if not episode_files:
            print("[WARN] 没有 episode 数据需要导出")
            return

        try:
            self._export_dir.mkdir(parents=True, exist_ok=True)
            observations = []
            next_observations = []
            actions = []
            rewards = []
            discounts = []
            dones = []
            is_demo = []

            for episode_file in episode_files:
                episode = load_episode(episode_file)
                num_steps = len(episode["action"]) - 1
                for idx in range(1, num_steps + 1):
                    observations.append(episode["observation"][idx - 1])
                    next_observations.append(episode["observation"][idx])
                    actions.append(episode["action"][idx])
                    rewards.append(np.float32(episode["reward"][idx]))
                    discounts.append(np.float32(episode["discount"][idx]))
                    dones.append(np.float32(episode["discount"][idx] == 0.0))
                    is_demo.append(np.float32(1.0))

            np.savez_compressed(
                self._export_dir / f"{export_prefix}.npz",
                observations=np.stack(observations),
                next_observations=np.stack(next_observations),
                actions=np.stack(actions),
                rewards=np.asarray(rewards, dtype=np.float32),
                discounts=np.asarray(discounts, dtype=np.float32),
                dones=np.asarray(dones, dtype=np.float32),
                is_demo=np.asarray(is_demo, dtype=np.float32),
            )
            print(f"[INFO] 训练兼容 NPZ 已保存: {(self._export_dir / f'{export_prefix}.npz').resolve()}")
        except Exception as e:
            print(f"[ERROR] NPZ导出失败: {e}")


def build_config_from_args(args: argparse.Namespace) -> CollectConfig:
    if args.successes_needed is None and args.num_episodes is None:
        args.num_episodes = 5
    if not args.show_camera and args.successes_needed is not None:
        raise ValueError("--successes-needed 依赖空格键标记成功，不能与 --no-show-camera 同时使用")
    return CollectConfig(
        exp_name=args.exp_name,
        num_episodes=args.num_episodes,
        successes_needed=args.successes_needed,
        max_steps=args.max_steps,
        episode_sleep=args.episode_sleep,
        reward_on_success=args.reward_on_success,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        factor=args.factor,
        buffer_dir=args.buffer_dir,
        export_dir=args.export_dir,
        export_name=args.export_name,
        export_format=args.export_format,
        show_camera=args.show_camera,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Piper demos in a hil-serl style CLI.")
    parser.add_argument("--exp-name", type=str, default="piper_push")
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--successes-needed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--episode-sleep", type=float, default=2.0)
    parser.add_argument("--reward-on-success", type=float, default=10.0)
    parser.add_argument("--camera-width", type=int, default=256)
    parser.add_argument("--camera-height", type=int, default=256)
    parser.add_argument("--factor", type=int, default=1000)
    parser.add_argument("--buffer-dir", type=Path, default=Path("buffer"))
    parser.add_argument("--export-dir", type=Path, default=Path("demo_data"))
    parser.add_argument("--export-name", type=str, default=None)
    parser.add_argument("--export-format", choices=("npz", "pkl", "both"), default="both")
    parser.add_argument("--show-camera", dest="show_camera", action="store_true", default=True)
    parser.add_argument("--no-show-camera", dest="show_camera", action="store_false")
    args = parser.parse_args()
    try:
        config = build_config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
        return
    collector = SimpleSpacemouseCollect(config)
    collector.collect()


if __name__ == '__main__':
    main()
