
import numpy as np
import torch


class RolloutBuffer:

    def __init__(
        self,
        num_agents=4,
        observation_size=63,
        global_state_size=196,
        gamma=0.99,
        gae_lambda=0.95
    ):

        self.num_agents = num_agents
        self.observation_size = observation_size
        self.global_state_size = global_state_size

        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.clear()

    def clear(self):

        self.observations = []
        self.global_states = []

        self.actions = []
        self.log_probs = []
        self.active_masks = []

        self.individual_rewards = []
        self.team_rewards = []

        self.values = []
        self.next_values = []

        self.terminated = []
        self.truncated = []

        self.advantages = None
        self.returns = None

    def __len__(self):

        return len(self.team_rewards)

    @staticmethod
    def to_numpy(data, dtype):

        if isinstance(data, torch.Tensor):

            data = data.detach().cpu().numpy()

        return np.array(
            data,
            dtype=dtype,
            copy=True
        )

    def add(
        self,
        observations,
        global_state,
        actions,
        log_probs,
        rewards,
        value,
        next_value,
        terminated,
        truncated,
        active_mask=None
    ):

        observations = self.to_numpy(
            observations, np.float32
        )

        global_state = self.to_numpy(
            global_state, np.float32
        )

        actions = self.to_numpy(
            actions, np.int64
        )

        log_probs = self.to_numpy(
            log_probs, np.float32
        )

        rewards = self.to_numpy(
            rewards, np.float32
        )

        # Default preserves compatibility with older synthetic tests.
        if active_mask is None:
            active_mask = np.ones(self.num_agents, dtype=np.bool_)
        active_mask = self.to_numpy(active_mask, np.bool_)
        if active_mask.shape != (self.num_agents,):
            raise ValueError("Invalid active mask shape")

        # Validate input dimensions
        if observations.shape != (
            self.num_agents,
            self.observation_size
        ):

            raise ValueError(
                "Invalid observation shape"
            )

        if global_state.shape != (
            self.global_state_size,
        ):

            raise ValueError(
                "Invalid global state shape"
            )

        if actions.shape != (self.num_agents,):

            raise ValueError(
                "Invalid action shape"
            )

        if log_probs.shape != (self.num_agents,):

            raise ValueError(
                "Invalid log probability shape"
            )

        if rewards.shape != (self.num_agents,):

            raise ValueError(
                "Invalid reward shape"
            )

        value = float(
            self.to_numpy(value, np.float32).item()
        )

        next_value = float(
            self.to_numpy(
                next_value, np.float32
            ).item()
        )

        # Store copies of transition information
        self.observations.append(observations)
        self.global_states.append(global_state)

        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.active_masks.append(active_mask)

        self.individual_rewards.append(rewards)

        # Cooperative team reward
        self.team_rewards.append(
            float(np.mean(rewards))
        )

        self.values.append(value)
        self.next_values.append(next_value)

        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))

        # Invalidate previously calculated GAE
        self.advantages = None
        self.returns = None

    def compute_returns_and_advantages(self):

        if len(self) == 0:

            raise ValueError(
                "Rollout buffer is empty"
            )

        advantages = np.zeros(
            len(self),
            dtype=np.float32
        )

        last_advantage = 0.0

        # Work backwards through the rollout
        for t in reversed(range(len(self))):

            # Do not bootstrap a naturally
            # terminated state.
            bootstrap_mask = (
                0.0 if self.terminated[t]
                else 1.0
            )

            # Do not propagate GAE across
            # episode boundaries.
            continuation_mask = (
                0.0
                if (
                    self.terminated[t]
                    or self.truncated[t]
                )
                else 1.0
            )

            delta = (
                self.team_rewards[t]
                + self.gamma
                * bootstrap_mask
                * self.next_values[t]
                - self.values[t]
            )

            last_advantage = (
                delta
                + self.gamma
                * self.gae_lambda
                * continuation_mask
                * last_advantage
            )

            advantages[t] = last_advantage

        self.advantages = advantages

        values = np.asarray(
            self.values,
            dtype=np.float32
        )

        self.returns = advantages + values

        return self.advantages, self.returns

    def get_tensors(
        self,
        device="cpu",
        normalize_advantages=True
    ):

        if self.advantages is None:

            self.compute_returns_and_advantages()

        advantages = torch.tensor(
            self.advantages,
            dtype=torch.float32,
            device=device
        )

        # Normalize only the actor advantages.
        # Keep the critic return targets unchanged.
        if (
            normalize_advantages
            and len(self) > 1
        ):

            advantages = (
                advantages - advantages.mean()
            ) / (
                advantages.std(unbiased=False)
                + 1e-8
            )

        return {

            "observations": torch.tensor(
                np.stack(self.observations),
                dtype=torch.float32,
                device=device
            ),

            "global_states": torch.tensor(
                np.stack(self.global_states),
                dtype=torch.float32,
                device=device
            ),

            "actions": torch.tensor(
                np.stack(self.actions),
                dtype=torch.long,
                device=device
            ),

            "old_log_probs": torch.tensor(
                np.stack(self.log_probs),
                dtype=torch.float32,
                device=device
            ),

            "active_masks": torch.tensor(
                np.stack(self.active_masks), dtype=torch.bool, device=device
            ),

            "individual_rewards": torch.tensor(
                np.stack(self.individual_rewards),
                dtype=torch.float32,
                device=device
            ),

            "team_rewards": torch.tensor(
                self.team_rewards,
                dtype=torch.float32,
                device=device
            ),

            "old_values": torch.tensor(
                self.values,
                dtype=torch.float32,
                device=device
            ),

            "next_values": torch.tensor(
                self.next_values,
                dtype=torch.float32,
                device=device
            ),

            "terminated": torch.tensor(
                self.terminated,
                dtype=torch.bool,
                device=device
            ),

            "truncated": torch.tensor(
                self.truncated,
                dtype=torch.bool,
                device=device
            ),

            "advantages": advantages,

            "returns": torch.tensor(
                self.returns,
                dtype=torch.float32,
                device=device
            )
        }
