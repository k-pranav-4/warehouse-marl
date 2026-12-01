
import torch
import torch.nn as nn


class Critic(nn.Module):

    def __init__(
        self,
        global_state_size=196,
        hidden_size=128
    ):

        super().__init__()

        self.global_state_size = global_state_size

        # Centralized value network
        self.network = nn.Sequential(

            nn.Linear(
                global_state_size,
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
                1
            )
        )

        self.initialize_weights()

    def initialize_weights(self):

        for layer in self.network:

            if isinstance(layer, nn.Linear):

                nn.init.orthogonal_(
                    layer.weight,
                    gain=2 ** 0.5
                )

                nn.init.constant_(
                    layer.bias,
                    0.0
                )

        # Value output layer
        nn.init.orthogonal_(
            self.network[-1].weight,
            gain=1.0
        )

    def forward(self, global_state):

        value = self.network(global_state)

        return value.squeeze(-1)

    def get_value(self, global_state):

        return self.forward(global_state)
