"""
Training script for the Blend RL agent.
"""
import os
import numpy as np
from pathlib import Path
from typing import Optional
import pickle

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.models.blend_env import BlendEnv
from src.models.env_utils import create_blend_environment
from config.config import PLAYLIST_LENGTH


class TrainingCallback(BaseCallback):
    """Callback for training progress logging."""
    
    def __init__(self, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
    
    def _on_step(self) -> bool:
        """Called after each environment step."""
        # Log rewards
        infos = self.locals.get('infos', [])
        for info in infos:
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])
                
                if self.verbose > 0:
                    print(f"Episode reward: {info['episode']['r']:.2f}, "
                          f"Episode length: {info['episode']['l']}")
        
        return True


def train_agent(
    env: BlendEnv,
    total_timesteps: int = 100000,
    learning_rate: float = 0.0001,
    exploration_initial_eps: float = 1.0,
    exploration_final_eps: float = 0.01,
    exploration_fraction: float = 0.1,
    buffer_size: int = 100000,
    batch_size: int = 32,
    train_freq: int = 4,
    target_update_interval: int = 1000,
    model_save_path: str = "models/blend_dqn",
    log_dir: str = "logs",
    verbose: int = 1
):
    """
    Train a DQN agent on the Blend environment.
    
    Args:
        env: BlendEnv instance
        total_timesteps: Total number of training steps
        learning_rate: Learning rate for the agent
        exploration_initial_eps: Initial epsilon for exploration
        exploration_final_eps: Final epsilon for exploration
        exploration_fraction: Fraction of training for exploration decay
        buffer_size: Size of replay buffer
        batch_size: Batch size for training
        train_freq: Frequency of training updates
        target_update_interval: Steps between target network updates
        model_save_path: Path to save the trained model
        log_dir: Directory for training logs
        verbose: Verbosity level
    """
    # Create directories
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Wrap environment in Monitor for logging
    env = Monitor(env, log_dir)
    
    # Create DQN agent
    print("=" * 60)
    print("Creating DQN Agent")
    print("=" * 60)
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print()
    
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        exploration_initial_eps=exploration_initial_eps,
        exploration_final_eps=exploration_final_eps,
        exploration_fraction=exploration_fraction,
        buffer_size=buffer_size,
        batch_size=batch_size,
        train_freq=train_freq,
        target_update_interval=target_update_interval,
        verbose=verbose,
        tensorboard_log=os.path.join(log_dir, "tensorboard")
    )
    
    # Create callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=os.path.join(log_dir, "checkpoints"),
        name_prefix="blend_dqn"
    )
    
    training_callback = TrainingCallback(verbose=verbose)
    
    # Train the agent
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps}")
    print()
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, training_callback],
        progress_bar=True
    )
    
    # Save final model
    final_model_path = f"{model_save_path}.zip"
    model.save(final_model_path)
    print(f"\nModel saved to {final_model_path}")
    
    return model


def main():
    """Main training script."""
    print("=" * 60)
    print("Spotify Blend - RL Agent Training")
    print("=" * 60)
    print()
    
    # Load user data
    user_1_path = Path("data/raw/user_1_data.pkl")
    user_2_path = Path("data/raw/user_2_data.pkl")
    
    if not user_1_path.exists():
        print("Error: User 1 data not found!")
        print("Please run data collection first:")
        print("  python src/data/collect_data.py")
        return
    
    if not user_2_path.exists():
        print("Error: User 2 data not found!")
        print("The blend system requires TWO users to work properly.")
        print("Please run data collection first:")
        print("  python src/data/collect_data.py")
        return
    
    try:
        # Create environment
        print("Creating environment...")
        env = create_blend_environment(
            user_1_path=str(user_1_path),
            user_2_path=str(user_2_path),
            playlist_length=PLAYLIST_LENGTH
        )
        print("Environment created!")
        print()
        
        # Import training config
        from config.config import (
            TRAINING_TIMESTEPS,
            LEARNING_RATE,
            EXPLORATION_INITIAL_EPS,
            EXPLORATION_FINAL_EPS,
            EXPLORATION_FRACTION
        )
        
        # Train agent
        model = train_agent(
            env,
            total_timesteps=TRAINING_TIMESTEPS,
            learning_rate=LEARNING_RATE,
            exploration_initial_eps=EXPLORATION_INITIAL_EPS,
            exploration_final_eps=EXPLORATION_FINAL_EPS,
            exploration_fraction=EXPLORATION_FRACTION,
            model_save_path="models/blend_dqn",
            log_dir="logs/training",
            verbose=1
        )
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        print(f"Model saved to: models/blend_dqn.zip")
        print(f"Logs saved to: logs/training/")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

