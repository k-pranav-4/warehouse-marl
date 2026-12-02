
from environment.warehouse import Warehouse


class WarehouseRLEnv:

    def __init__(self, max_steps=200, observation_mode="local"):

        if max_steps <= 0:
            raise ValueError(
                "max_steps must be positive"
            )

        self.env = Warehouse(observation_mode=observation_mode)

        self.max_steps = max_steps

        self.num_agents = self.env.num_robots

        self.agent_ids = list(self.env.robots)

        self.observation_size = (
            self.env.observation_size
        )

        self.action_size = self.env.action_size

        self.global_state_size = (
            self.env.global_state_size
        )

        self.episode_count = 0

        self.terminated = False
        self.truncated = False

    def reset(self):

        self.env.reset()

        self.terminated = False
        self.truncated = False

        self.episode_count += 1

        observations = self.env.get_observations()

        info = self.get_info()

        return observations, info

    def step(self, actions):

        # Prevent additional steps after episode ending
        if self.terminated or self.truncated:

            raise RuntimeError(
                "Episode has ended. Call reset()."
            )

        # Execute joint robot actions
        self.env.step(actions)

        # Natural task termination
        self.terminated = self.env.all_delivered()

        # External time limit
        self.truncated = (
            self.env.step_count >= self.max_steps
            and not self.terminated
        )

        # Collect observations
        observations = self.env.get_observations()

        # Collect individual agent rewards
        rewards = self.env.last_rewards.copy()

        # Collect additional episode information
        info = self.get_info()

        return (
            observations,
            rewards,
            self.terminated,
            self.truncated,
            info
        )

    def get_info(self):

        if self.terminated:

            status = "SUCCESS"

        elif self.truncated:

            status = "TIMEOUT"

        else:

            status = "RUNNING"

        return {

            "episode": self.episode_count,

            "step": self.env.step_count,

            "max_steps": self.max_steps,

            "status": status,

            "success": self.terminated,

            "global_state":
                self.env.get_global_state(),

            "task_metrics":
                self.env.get_task_metrics(),

            "safety_metrics":
                self.env.get_safety_metrics(),

            "reward_metrics":
                self.env.get_reward_metrics(),

            "agent_delivered": {
                robot_id: robot.delivered
                for robot_id, robot
                in self.env.robots.items()
            }
        }

    def get_global_state(self):

        return self.env.get_global_state()

    def is_done(self):

        return self.terminated or self.truncated

    def render(self):

        self.env.render()
