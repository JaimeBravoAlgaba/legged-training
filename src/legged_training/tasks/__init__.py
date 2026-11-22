"""Gym registration, deferred until Isaac Lab has launched."""
from legged_training import TASK_ID


def register_tasks() -> None:
    import gymnasium as gym

    if TASK_ID not in gym.registry:
        gym.register(
            id=TASK_ID,
            entry_point="legged_training.envs.static_residual_env:StaticResidualEnv",
            disable_env_checker=True,
        )
