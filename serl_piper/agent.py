from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, Tuple
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .networks import PixelSACModel


# #region debug-point D:agent-report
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
class SACLearnerConfig:
    feature_dim: int = 256
    hidden_dim: int = 256
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    discount: float = 0.99
    tau: float = 0.01
    init_temperature: float = 0.1
    target_entropy_scale: float = 1.0
    update_to_data_ratio: int = 1
    max_grad_norm: float = 10.0
    actor_update_period: int = 1
    demo_bc_coef: float = 0.1


class SACLearner:
    def __init__(self, obs_shape: Tuple[int, ...], action_shape: Tuple[int, ...], device: torch.device, config: SACLearnerConfig):
        self.device = device
        self.config = config
        self.action_dim = int(np.prod(action_shape))
        self.model = PixelSACModel(obs_shape, self.action_dim, config.feature_dim, config.hidden_dim).to(device)
        self.target_critic = PixelSACModel(obs_shape, self.action_dim, config.feature_dim, config.hidden_dim).to(device)
        self.target_critic.load_state_dict(self.model.state_dict())
        for param in self.target_critic.parameters():
            param.requires_grad = False

        self.actor_opt = torch.optim.Adam(
            list(self.model.encoder.parameters()) + list(self.model.actor.parameters()),
            lr=config.actor_lr,
        )
        self.critic_opt = torch.optim.Adam(
            list(self.model.encoder.parameters()) + list(self.model.critic.parameters()),
            lr=config.critic_lr,
        )

        init_temp = np.log(config.init_temperature)
        self.log_alpha = torch.tensor([init_temp], device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.target_entropy = -float(self.action_dim) * config.target_entropy_scale
        self.train_step = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist = self.model.policy(obs)
            action = dist.mean if deterministic else dist.sample()
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.train_step += 1
        # #region debug-point D:agent-update-entry
        if self.train_step <= 3:
            _debug_report(
                "D",
                "agent.py:update:start",
                "[DEBUG] learner update entered",
                {"train_step": self.train_step, "batch_size": int(batch["actions"].shape[0])},
            )
        # #endregion
        observations = batch["observations"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        discounts = batch["discounts"].to(self.device)
        next_observations = batch["next_observations"].to(self.device)
        dones = batch["dones"].to(self.device)

        metrics: Dict[str, float] = {}
        demo_mask = None
        if "is_demo" in batch:
            demo_mask = batch["is_demo"].to(self.device).view(-1) > 0.5
            metrics["demo_fraction"] = float(demo_mask.float().mean().item())

        with torch.no_grad():
            next_dist = self.model.policy(next_observations)
            next_action = next_dist.rsample()
            next_log_prob = next_dist.log_prob(next_action)
            next_features = self.target_critic.encode(next_observations)
            target_q1, target_q2 = self.target_critic.critic(next_features, next_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target_q = rewards + discounts * (1.0 - dones) * target_v

        critic_features = self.model.encode(observations)
        current_q1, current_q2 = self.model.critic(critic_features, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.model.encoder.parameters()) + list(self.model.critic.parameters()),
            self.config.max_grad_norm,
        )
        self.critic_opt.step()

        actor_loss = torch.tensor(0.0, device=self.device)
        alpha_loss = torch.tensor(0.0, device=self.device)
        log_prob = torch.zeros_like(rewards)
        if self.train_step % self.config.actor_update_period == 0:
            for param in self.model.critic.parameters():
                param.requires_grad_(False)

            dist = self.model.policy(observations)
            sampled_action = dist.rsample()
            log_prob = dist.log_prob(sampled_action)
            actor_features = self.model.encode(observations)
            actor_q1, actor_q2 = self.model.critic(actor_features, sampled_action)
            actor_q = torch.min(actor_q1, actor_q2)
            actor_loss = (self.alpha.detach() * log_prob - actor_q).mean()

            if demo_mask is not None and demo_mask.any():
                bc_log_prob = dist.log_prob(actions)
                bc_loss = -bc_log_prob[demo_mask].mean()
                actor_loss = actor_loss + self.config.demo_bc_coef * bc_loss
                metrics["demo_bc_loss"] = float(bc_loss.item())

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.model.encoder.parameters()) + list(self.model.actor.parameters()),
                self.config.max_grad_norm,
            )
            self.actor_opt.step()

            alpha_loss = -(self.log_alpha * (-log_prob.detach() - self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

            for param in self.model.critic.parameters():
                param.requires_grad_(True)

        self._soft_update_targets()

        metrics.update(
            {
                "train_step": float(self.train_step),
                "critic_loss": float(critic_loss.item()),
                "actor_loss": float(actor_loss.item()),
                "alpha_loss": float(alpha_loss.item()),
                "alpha": float(self.alpha.item()),
                "batch_reward": float(rewards.mean().item()),
                "target_q": float(target_q.mean().item()),
            }
        )
        return metrics

    def state_dict(self) -> Dict:
        return {
            "model": self.model.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "train_step": self.train_step,
            "config": asdict(self.config),
        }

    def load_state_dict(self, payload: Dict) -> None:
        self.model.load_state_dict(payload["model"])
        self.target_critic.load_state_dict(payload["target_critic"])
        self.actor_opt.load_state_dict(payload["actor_opt"])
        self.critic_opt.load_state_dict(payload["critic_opt"])
        self.alpha_opt.load_state_dict(payload["alpha_opt"])
        self.log_alpha.data.copy_(payload["log_alpha"].to(self.device))
        self.train_step = int(payload.get("train_step", 0))

    def export_actor_weights(self) -> Dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().clone()
            for key, value in self.model.state_dict().items()
        }

    def _soft_update_targets(self) -> None:
        tau = self.config.tau
        source_modules = [self.model.encoder, self.model.critic]
        target_modules = [self.target_critic.encoder, self.target_critic.critic]
        for target_module, source_module in zip(target_modules, source_modules):
            for target_param, param in zip(target_module.parameters(), source_module.parameters()):
                target_param.data.mul_(1.0 - tau).add_(param.data, alpha=tau)
            for target_buffer, source_buffer in zip(target_module.buffers(), source_module.buffers()):
                target_buffer.data.copy_(source_buffer.data)

