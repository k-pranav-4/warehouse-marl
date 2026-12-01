
import torch
import torch.nn as nn

from torch.distributions import Categorical


class Actor(nn.Module):

    def __init__(
        self,
        observation_size=63,
        action_size=5,
        hidden_size=128
    ):

        super().__init__()

        self.observation_size = observation_size
        self.action_size = action_size

        # Shared policy network
        self.network = nn.Sequential(

            nn.Linear(
                observation_size,
                hidden_size
            ),

            nn.Tanh(),

            nn.Linear(
                hidden_size,
                hidden_size
            ),

            nn.Tanh(),

            nn.Linear(
                hidden_size,
                action_size
            )
        )

        # Initialize network parameters
        self.initialize_weights()

    def initialize_weights(self):

        for layer in self.network:

            if isinstance(layer, nn.Linear):

                nn.init.orthogonal_(
                    layer.weight,
                    gain=2 ** 0.5
                )

                nn.init.constant_(
                    layer.bias, 0.0
                )

        # Small initial output weights
        nn.init.orthogonal_(
            self.network[-1].weight,
            gain=0.01
        )

    def forward(self, observation):

        logits = self.network(observation)

        return logits

    def get_distribution(self, observation):

        logits = self.forward(observation)

        return Categorical(logits=logits)

    def get_action_probabilities(self, observation):

        distribution = self.get_distribution(
            observation
        )

        return distribution.probs

    def select_action(
        self,
        observation,
        deterministic=False
    ):

        distribution = self.get_distribution(
            observation
        )

        if deterministic:

            action = torch.argmax(
                distribution.logits,
                dim=-1
            )

        else:

            action = distribution.sample()

        log_prob = distribution.log_prob(action)

        entropy = distribution.entropy()

        return action, log_prob, entropy

    def evaluate_actions(
        self,
        observations,
        actions
    ):

        distribution = self.get_distribution(
            observations
        )

        log_probs = distribution.log_prob(
            actions
        )

        entropy = distribution.entropy()

        return log_probs, entropy
