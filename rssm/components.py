#!/usr/bin/env python3
"""Phase 2.2.1 RSSM components for latent dynamics modeling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class RSSMState:
    """Container for deterministic and stochastic latent states."""

    deter: torch.Tensor
    stoch: torch.Tensor


class ObservationEncoder(nn.Module):
    """Map DINO embedding to RSSM observation feature."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RSSMDynamics(nn.Module):
    """Core RSSM recurrent dynamics with prior/posterior heads."""

    def __init__(
        self,
        action_dim: int,
        obs_embed_dim: int = 256,
        deter_dim: int = 128,
        stoch_dim: int = 32,
    ):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.action_dim = action_dim

        self.rnn = nn.GRUCell(stoch_dim + action_dim, deter_dim)
        self.prior_head = nn.Linear(deter_dim, 2 * stoch_dim)
        self.post_head = nn.Linear(deter_dim + obs_embed_dim, 2 * stoch_dim)

    def init_state(self, batch_size: int, device: torch.device | str) -> RSSMState:
        deter = torch.zeros(batch_size, self.deter_dim, device=device)
        stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        return RSSMState(deter=deter, stoch=stoch)

    @staticmethod
    def _sample(mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mean)
        return mean + eps * std

    @staticmethod
    def _mean_std(params: torch.Tensor, min_std: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = torch.chunk(params, 2, dim=-1)
        std = torch.nn.functional.softplus(raw_std) + min_std
        return mean, std

    def prior(self, prev_state: RSSMState, action: torch.Tensor) -> tuple[RSSMState, dict]:
        deter = self.rnn(torch.cat([prev_state.stoch, action], dim=-1), prev_state.deter)
        prior_params = self.prior_head(deter)
        prior_mean, prior_std = self._mean_std(prior_params)
        stoch = self._sample(prior_mean, prior_std)
        next_state = RSSMState(deter=deter, stoch=stoch)
        stats = {"mean": prior_mean, "std": prior_std}
        return next_state, stats

    def posterior(
        self,
        prior_state: RSSMState,
        obs_embed: torch.Tensor,
    ) -> tuple[RSSMState, dict]:
        post_params = self.post_head(torch.cat([prior_state.deter, obs_embed], dim=-1))
        post_mean, post_std = self._mean_std(post_params)
        stoch = self._sample(post_mean, post_std)
        post_state = RSSMState(deter=prior_state.deter, stoch=stoch)
        stats = {"mean": post_mean, "std": post_std}
        return post_state, stats


class RSSMDecoder(nn.Module):
    """Decode latent state back to embedding space for reconstruction loss."""

    def __init__(self, deter_dim: int = 128, stoch_dim: int = 32, output_dim: int = 384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, 256),
            nn.ELU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, state: RSSMState) -> torch.Tensor:
        return self.net(torch.cat([state.deter, state.stoch], dim=-1))


class RSSMModel(nn.Module):
    """High-level container with encoder, dynamics, and decoder."""

    def __init__(
        self,
        action_dim: int,
        input_dim: int = 384,
        obs_embed_dim: int = 256,
        deter_dim: int = 128,
        stoch_dim: int = 32,
    ):
        super().__init__()
        self.encoder = ObservationEncoder(input_dim=input_dim, hidden_dim=obs_embed_dim)
        self.dynamics = RSSMDynamics(
            action_dim=action_dim,
            obs_embed_dim=obs_embed_dim,
            deter_dim=deter_dim,
            stoch_dim=stoch_dim,
        )
        self.decoder = RSSMDecoder(deter_dim=deter_dim, stoch_dim=stoch_dim, output_dim=input_dim)

    def forward_step(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
        obs_embedding: torch.Tensor,
    ) -> dict:
        obs_feat = self.encoder(obs_embedding)
        prior_state, prior_stats = self.dynamics.prior(prev_state, action)
        post_state, post_stats = self.dynamics.posterior(prior_state, obs_feat)
        recon = self.decoder(post_state)
        return {
            "obs_feat": obs_feat,
            "prior_state": prior_state,
            "prior_stats": prior_stats,
            "post_state": post_state,
            "post_stats": post_stats,
            "reconstruction": recon,
        }
