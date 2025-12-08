"""
Training script for the Blend RL model.
Trains an RL agent to create blended playlists using Stable-Baselines3.
"""
from src.models.env_utils import create_blend_environment
from pathlib import Path
import pickle
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import gymnasium as gym

def main():
    """Train the RL model."""
    print("=" * 60)
    print("Training Blend RL Model")
    print("=" * 60)
    print()
    
    # Check if user data exists
    user_1_path = Path("data/raw/user_1_data.pkl")
    if not user_1_path.exists():
        print("Error: User data not found!")
        print("Please run data collection first:")
        print("  python src/data/collect_data.py")
        sys.exit(1)
    
    # Load candidate pool if it exists
    candidate_pool = None
    pool_path = Path("data/raw/candidate_pool.pkl")
    if pool_path.exists():
        print(f"Loading candidate pool from {pool_path}...")
        with open(pool_path, 'rb') as f:
            candidate_pool = pickle.load(f)
        print(f"Loaded {len(candidate_pool)} candidate songs")
    else:
        print("Warning: Candidate pool not found.")
        print("The environment will build one automatically, but it may be slower.")
        print("Consider running: python build_candidate_pool.py")
    print()
    
    # Create environment
    print("Creating training environment...")
    try:
        # Create a function to make the environment
        def make_env():
            env = create_blend_environment(
                user_1_path=str(user_1_path),
                candidate_pool=candidate_pool,
                playlist_length=30
            )
            return env
        
        # Register the environment if needed
        # For now, we'll create a single environment
        env = make_env()
        
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        print()
        
        # Create evaluation environment
        eval_env = make_env()
        
        # Create model
        print("Initializing PPO model...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            tensorboard_log="./logs/tensorboard"
        )
        
        print("Model initialized!")
        print()
        
        # Setup callbacks
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path="./models/best_model",
            log_path="./logs/eval",
            eval_freq=5000,
            deterministic=True,
            render=False
        )
        
        checkpoint_callback = CheckpointCallback(
            save_freq=10000,
            save_path="./models/checkpoints",
            name_prefix="blend_model"
        )
        
        # Train the model
        print("=" * 60)
        print("Starting Training")
        print("=" * 60)
        print()
        print("Training parameters:")
        print("- Algorithm: PPO (Proximal Policy Optimization)")
        print("- Total timesteps: 100,000 (default)")
        print("- Checkpoints every 10,000 steps")
        print("- Evaluation every 5,000 steps")
        print()
        print("To view training progress:")
        print("  tensorboard --logdir ./logs/tensorboard")
        print()
        print("Training... (this may take a while)")
        print()
        
        total_timesteps = 100000
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, checkpoint_callback],
            progress_bar=True
        )
        
        # Save final model
        final_model_path = "./models/blend_model_final"
        model.save(final_model_path)
        
        print()
        print("=" * 60)
        print("Training Complete!")
        print("=" * 60)
        print(f"Model saved to: {final_model_path}")
        print(f"Best model saved to: ./models/best_model")
        print()
        print("Next steps:")
        print("1. Test the trained model: python test_trained_model.py")
        print("2. Evaluate performance: python evaluate_model.py")
        print()
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()







