#!/usr/bin/env python3
"""Phase 4.2.1: Residual SAC actor/critic.

MLP [256, 256] for Gaussian actor and twin Q-critics.
Action space: δa ∈ [−0.3, +0.3] rad (6-dim), enforced via tanh squashing.

References:
  Haarnoja et al. "Soft Actor-Critic" (2018)
  Paper §4.5 — Residual SAC combined action: q_applied = q_nominal + α·δa
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

# ── Constants ─────────────────────────────────────────────────────────────────
LOG_STD_MIN = -20
LOG_STD_MAX = 2


# ── MLP builder ───────────────────────────────────────────────────────────────

def _mlp(in_dim: int, hidden: Tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


# ── Gaussian Actor ─────────────────────────────────────────────────────────────

class GaussianActor(nn.Module):
    """Squashed Gaussian policy.

    Outputs an action in [-action_scale, +action_scale]^act_dim via tanh.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Tuple[int, ...] = (256, 256),
        action_scale: float = 0.3,
    ) -> None:
        super().__init__()
        self.action_scale = action_scale
        prev = obs_dim
        trunk_layers: list[nn.Module] = []
        for h in hidden:
            trunk_layers.append(nn.Linear(prev, h))
            trunk_layers.append(nn.ReLU())
            prev = h
        self.trunk = nn.Sequential(*trunk_layers)
        self.mean_head    = nn.Linear(prev, act_dim)
        self.log_std_head = nn.Linear(prev, act_dim)

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (mean, log_std) in raw (pre-squash) space."""
        x = self.trunk(obs)
        mean    = self.mean_head(x)
        log_std = self.log_std_head(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (action, log_prob) with action in [-action_scale, +action_scale]."""
        mean, log_std = self(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        x_t = dist.rsample()                           # reparameterised sample
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale

        # Log-prob with Jacobian correction for tanh squashing
        log_prob = dist.log_prob(x_t) - torch.log(
            self.action_scale * (1.0 - y_t.pow(2)) + 1e-6
        )
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Numpy interface: obs → numpy action."""
        obs_t = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mean, _ = self(obs_t)
                action = torch.tanh(mean) * self.action_scale
            else:
                action, _ = self.sample(obs_t)
        return action.squeeze(0).numpy()


# ── Twin Q-Network ────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """Single Q-network: (obs, action) → scalar Q-value."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        self.net = _mlp(obs_dim + act_dim, hidden, 1)

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer."""

    def __init__(self, capacity: int = 100_000) -> None:
        self._buf: deque = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: float,
    ) -> None:
        self._buf.append((
            np.array(obs,      dtype=np.float32),
            np.array(action,   dtype=np.float32),
            float(reward),
            np.array(next_obs, dtype=np.float32),
            float(done),
        ))

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]:
        batch = random.sample(self._buf, batch_size)
        obs, act, rew, nobs, done = zip(*batch)
        return (
            torch.FloatTensor(np.stack(obs)),
            torch.FloatTensor(np.stack(act)),
            torch.FloatTensor(rew).unsqueeze(1),
            torch.FloatTensor(np.stack(nobs)),
            torch.FloatTensor(done).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self._buf)


# ── SAC Agent ─────────────────────────────────────────────────────────────────

class SACAgent:
    """Soft Actor-Critic with auto-tuned temperature.

    Task 4.2.1: MLP [256, 256] for actor and critics.
    Task 4.2.2: action_scale=RESIDUAL_BOUND=0.3 rad enforces residual bounds.
    """

    def __init__(
        self,
        obs_dim: int = 16,
        act_dim: int = 6,
        hidden: Tuple[int, ...] = (256, 256),
        action_scale: float = 0.3,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha_init: float = 0.2,
        auto_alpha: bool = True,
        target_entropy: Optional[float] = None,
        buffer_size: int = 100_000,
        batch_size: int = 256,
        warmup_steps: int = 1000,
        update_every: int = 4,
    ) -> None:
        self.gamma       = gamma
        self.tau         = tau
        self.batch_size  = batch_size
        self.warmup_steps = warmup_steps
        self.update_every = update_every
        self._total_steps = 0
        self._alpha_val   = alpha_init

        # Networks
        self.actor          = GaussianActor(obs_dim, act_dim, hidden, action_scale)
        self.critic1        = QNetwork(obs_dim, act_dim, hidden)
        self.critic2        = QNetwork(obs_dim, act_dim, hidden)
        self.target_critic1 = QNetwork(obs_dim, act_dim, hidden)
        self.target_critic2 = QNetwork(obs_dim, act_dim, hidden)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        # Disable grad for target networks
        for p in self.target_critic1.parameters():
            p.requires_grad = False
        for p in self.target_critic2.parameters():
            p.requires_grad = False

        self.actor_opt   = Adam(self.actor.parameters(),   lr=lr)
        self.critic1_opt = Adam(self.critic1.parameters(), lr=lr)
        self.critic2_opt = Adam(self.critic2.parameters(), lr=lr)

        # Auto-tuned temperature
        self.auto_alpha = auto_alpha
        if auto_alpha:
            self.target_entropy = (
                target_entropy if target_entropy is not None else -float(act_dim)
            )
            self.log_alpha = torch.zeros(1, requires_grad=True)
            self.alpha_opt = Adam([self.log_alpha], lr=lr)
        else:
            self.log_alpha = torch.tensor([math.log(alpha_init)])

        self.replay_buffer = ReplayBuffer(buffer_size)

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    # ── Interaction interface ─────────────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        """Select action (numpy in/out). Used during rollout."""
        return self.actor.select_action(obs, deterministic)

    def push(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: float,
    ) -> None:
        """Store a transition and increment step counter."""
        self.replay_buffer.push(obs, action, reward, next_obs, done)
        self._total_steps += 1

    def should_update(self) -> bool:
        """True when buffer is warm and it's time to update."""
        return (
            len(self.replay_buffer) >= self.warmup_steps
            and self._total_steps % self.update_every == 0
        )

    # ── Update step ──────────────────────────────────────────────────────────

    def update(self) -> Dict[str, float]:
        """One SAC gradient update. Returns loss dict."""
        obs, action, reward, next_obs, done = self.replay_buffer.sample(
            self.batch_size
        )
        alpha = self.alpha

        # ── Critic targets ────────────────────────────────────────────────────
        with torch.no_grad():
            next_action, next_log_pi = self.actor.sample(next_obs)
            q1_next = self.target_critic1(next_obs, next_action)
            q2_next = self.target_critic2(next_obs, next_action)
            q_next  = torch.min(q1_next, q2_next) - alpha * next_log_pi
            q_target = reward + self.gamma * (1.0 - done) * q_next

        # ── Critic loss ───────────────────────────────────────────────────────
        q1 = self.critic1(obs, action)
        q2 = self.critic2(obs, action)
        c1_loss = F.mse_loss(q1, q_target)
        c2_loss = F.mse_loss(q2, q_target)

        self.critic1_opt.zero_grad()
        c1_loss.backward()
        self.critic1_opt.step()

        self.critic2_opt.zero_grad()
        c2_loss.backward()
        self.critic2_opt.step()

        # ── Actor loss ────────────────────────────────────────────────────────
        new_action, log_pi = self.actor.sample(obs)
        q1_new = self.critic1(obs, new_action)
        q2_new = self.critic2(obs, new_action)
        actor_loss = (alpha * log_pi - torch.min(q1_new, q2_new)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ── Temperature loss ──────────────────────────────────────────────────
        alpha_loss_val = 0.0
        if self.auto_alpha:
            alpha_loss = -(
                self.log_alpha.exp() * (log_pi + self.target_entropy).detach()
            ).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            alpha_loss_val = float(alpha_loss.item())

        # ── Soft target update ────────────────────────────────────────────────
        tau = self.tau
        for p, tp in zip(self.critic1.parameters(),
                         self.target_critic1.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * p.data)
        for p, tp in zip(self.critic2.parameters(),
                         self.target_critic2.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * p.data)

        return {
            "critic1_loss": float(c1_loss.item()),
            "critic2_loss": float(c2_loss.item()),
            "actor_loss":   float(actor_loss.item()),
            "alpha_loss":   alpha_loss_val,
            "alpha":        self.alpha,
        }

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "actor":          self.actor.state_dict(),
            "critic1":        self.critic1.state_dict(),
            "critic2":        self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "log_alpha":      self.log_alpha.detach().clone(),
            "total_steps":    self._total_steps,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.actor.load_state_dict(ckpt["actor"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.target_critic2.load_state_dict(ckpt["target_critic2"])
        if "log_alpha" in ckpt:
            with torch.no_grad():
                self.log_alpha.copy_(ckpt["log_alpha"])
        if "total_steps" in ckpt:
            self._total_steps = int(ckpt["total_steps"])
