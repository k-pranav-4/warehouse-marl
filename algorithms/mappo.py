
import math

import torch
import torch.nn.functional as F
import numpy as np


class MAPPO:

    def __init__(
        self,
        actor,
        critic,
        actor_lr=3e-4,
        critic_lr=3e-4,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        value_loss_coef=0.5,
        update_epochs=4,
        minibatch_size=64,
        max_grad_norm=0.5,
        device="cpu"
    ):

        self.device = torch.device(device)

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef

        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm

        if update_epochs < 1 or minibatch_size < 1:
            raise ValueError(
                "Epochs and minibatch size must be positive"
            )

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=actor_lr,
            eps=1e-5
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=critic_lr,
            eps=1e-5
        )

        self.update_count = 0

    @staticmethod
    def clipped_policy_loss(
        ratios,
        advantages,
        clip_epsilon
    ):

        surrogate_1 = ratios * advantages

        surrogate_2 = torch.clamp(
            ratios,
            1.0 - clip_epsilon,
            1.0 + clip_epsilon
        ) * advantages

        policy_loss = -torch.min(
            surrogate_1,
            surrogate_2
        ).mean()

        return policy_loss

    def update(self, buffer):

        if len(buffer) == 0:

            raise ValueError(
                "Cannot update using an empty buffer"
            )

        self.actor.train()
        self.critic.train()

        data = buffer.get_tensors(
            device=self.device,
            normalize_advantages=True
        )

        observations = data["observations"]
        global_states = data["global_states"]

        actions = data["actions"]
        old_log_probs = data["old_log_probs"]
        active_masks = data["active_masks"]

        advantages = data["advantages"]
        returns = data["returns"]

        num_steps = len(buffer)

        metrics = {
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
            "actor_grad_norm": [],
            "critic_grad_norm": []
        }

        batch_weights = []
        actor_weights = []
        actor_keys = {"actor_loss", "entropy", "approx_kl", "clip_fraction", "actor_grad_norm"}

        # Reuse this on-policy rollout for
        # a limited number of PPO epochs.
        for epoch in range(self.update_epochs):

            indices = torch.randperm(
                num_steps,
                device=self.device
            )

            for start in range(
                0,
                num_steps,
                self.minibatch_size
            ):

                batch_indices = indices[
                    start:start + self.minibatch_size
                ]

                batch_observations = (
                    observations[batch_indices]
                )

                batch_states = (
                    global_states[batch_indices]
                )

                batch_actions = (
                    actions[batch_indices]
                )

                batch_old_log_probs = (
                    old_log_probs[batch_indices]
                )

                # Shared advantage for all agents
                batch_advantages = (
                    advantages[batch_indices]
                    .unsqueeze(-1)
                )

                batch_returns = (
                    returns[batch_indices]
                )

                # ==========================
                # 1. ACTOR OPTIMIZATION
                # ==========================

                mask = active_masks[batch_indices]
                active_count = int(mask.sum().item())
                # Filter before evaluating the Actor, so inactive entries
                # cannot affect gradients or policy diagnostics.
                if active_count:
                    new_log_probs, entropy = self.actor.evaluate_actions(
                        batch_observations[mask], batch_actions[mask]
                    )
                    log_ratios = new_log_probs - batch_old_log_probs[mask]
                    ratios = log_ratios.exp()
                    active_advantages = batch_advantages.expand_as(mask)[mask]
                    actor_loss = self.clipped_policy_loss(
                        ratios, active_advantages, self.clip_epsilon
                    )
                    entropy_mean = entropy.mean()
                    policy_loss = actor_loss - self.entropy_coef * entropy_mean
                    if not torch.isfinite(policy_loss):
                        raise FloatingPointError("Non-finite actor loss")
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    policy_loss.backward()
                    actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.actor.parameters(), self.max_grad_norm,
                        error_if_nonfinite=True
                    )
                    self.actor_optimizer.step()
                    with torch.no_grad():
                        approx_kl = ((ratios - 1.0) - log_ratios).mean()
                        clip_fraction = (torch.abs(ratios - 1.0) > self.clip_epsilon).float().mean()
                    for key, value in {
                        "actor_loss": actor_loss, "entropy": entropy_mean,
                        "approx_kl": approx_kl, "clip_fraction": clip_fraction,
                        "actor_grad_norm": actor_grad_norm
                    }.items():
                        metrics[key].append(value.item())
                    actor_weights.append(active_count)
                else:
                    # Skip Adam entirely, including momentum updates.
                    self.actor_optimizer.zero_grad(set_to_none=True)

                # ==========================
                # 2. CRITIC OPTIMIZATION
                # ==========================

                predicted_values = self.critic(
                    batch_states
                )

                critic_loss = F.mse_loss(
                    predicted_values,
                    batch_returns
                )

                value_loss = (
                    self.value_loss_coef
                    * critic_loss
                )

                if not torch.isfinite(value_loss):
                    raise FloatingPointError(
                        "Non-finite critic loss"
                    )

                self.critic_optimizer.zero_grad()

                value_loss.backward()

                critic_grad_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(),
                        self.max_grad_norm,
                        error_if_nonfinite=True
                    )
                )

                self.critic_optimizer.step()

                # ==========================
                # 3. TRAINING DIAGNOSTICS
                # ==========================

                metrics["critic_loss"].append(critic_loss.item())
                metrics["critic_grad_norm"].append(critic_grad_norm.item())

                batch_weights.append(
                    len(batch_indices)
                )

        self.update_count += 1

        # Weighted average to account for
        # the smaller final minibatch.
        result = {
            key: float(
                np.average(
                    values,
                    weights=actor_weights if key in actor_keys else batch_weights
                )
            ) if values else 0.0
            for key, values in metrics.items()
        }

        result["update"] = self.update_count
        result["rollout_steps"] = num_steps

        result["agent_transitions"] = (
            num_steps * buffer.num_agents
        )

        result["active_agent_transitions"] = int(active_masks.sum().item())
        result["inactive_agent_transitions"] = result["agent_transitions"] - result["active_agent_transitions"]
        result["actor_optimizer_steps"] = len(actor_weights)
        result["optimizer_steps"] = len(
            batch_weights
        )

        result["max_entropy"] = math.log(
            self.actor.action_size
        )

        return result
