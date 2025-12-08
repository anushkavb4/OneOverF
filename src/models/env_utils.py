"""
Utility functions for creating and managing RL environments.
"""
from typing import Dict, List, Tuple
from pathlib import Path
import pickle
from src.models.blend_env import BlendEnv
from src.data.data_collector import DataCollector
from src.data.preprocessing import DataPreprocessor
from config.config import PLAYLIST_LENGTH, MAX_CANDIDATE_SONGS


def create_blend_environment(
    user_1_data: Dict = None,
    user_2_data: Dict = None,
    user_1_path: str = None,
    user_2_path: str = None,
    candidate_pool: List[Dict] = None,
    playlist_length: int = PLAYLIST_LENGTH
) -> BlendEnv:
    """
    Create a Blend environment from user data.
    
    Args:
        user_1_data: First user's data dict (or None to load from file)
        user_2_data: Second user's data dict (or None to load from file)
        user_1_path: Path to load user 1 data from (if user_1_data is None)
        user_2_path: Path to load user 2 data from (if user_2_data is None)
        candidate_pool: Pre-built candidate song pool (or None to build)
        playlist_length: Target playlist length
    
    Returns:
        Initialized BlendEnv instance
    """
    # Load user data if not provided
    if user_1_data is None:
        if user_1_path is None:
            user_1_path = "data/raw/user_1_data.pkl"
        with open(user_1_path, 'rb') as f:
            user_1_data = pickle.load(f)
    
    if user_2_data is None:
        if user_2_path is None:
            user_2_path = "data/raw/user_2_data.pkl"
        # Load user 2 data
        try:
            with open(user_2_path, 'rb') as f:
                user_2_data = pickle.load(f)
        except FileNotFoundError:
            print("\n" + "=" * 60)
            print("ERROR: User 2 data not found!")
            print("=" * 60)
            print(f"Expected file: {user_2_path}")
            print("\nThe blend system requires TWO users to work properly.")
            print("Please collect data for User 2 first:")
            print("  python src/data/collect_data.py")
            print("\nIf you want to test with a single user, you should:")
            print("1. Collect data for User 2 (even if it's a different account)")
            print("2. Or create a copy: cp data/raw/user_1_data.pkl data/raw/user_2_data.pkl")
            print("   (Note: This will blend a user with themselves, which isn't ideal)")
            raise FileNotFoundError(f"User 2 data not found at {user_2_path}")
    
    # Validate that both users are different
    user_1_id = user_1_data.get('user_id', 'unknown')
    user_2_id = user_2_data.get('user_id', 'unknown')
    
    if user_1_id == user_2_id:
        print("\n" + "=" * 60)
        print("⚠ WARNING: Both users have the same User ID!")
        print("=" * 60)
        print(f"User ID: {user_1_id}")
        print("\nYou're blending a user with themselves, which may not produce")
        print("meaningful results. For a proper blend, use two different users.")
        print("=" * 60)
        print()
    
    # Build candidate pool if not provided
    if candidate_pool is None:
        collector = DataCollector()
        candidate_pool = collector.build_candidate_pool(
            user_1_data,
            user_2_data,
            max_songs=MAX_CANDIDATE_SONGS
        )
    
    # Create environment
    env = BlendEnv(
        user_1_data=user_1_data,
        user_2_data=user_2_data,
        candidate_songs=candidate_pool,
        playlist_length=playlist_length
    )
    
    return env


def test_environment(env: BlendEnv, num_steps: int = 10):
    """
    Test the environment with random actions.
    
    Args:
        env: BlendEnv instance
        num_steps: Number of steps to test
    """
    print("Testing Blend Environment...")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print()
    
    obs, info = env.reset()
    print(f"Initial state shape: {obs.shape}")
    print(f"Initial info: {info}")
    print()
    
    total_reward = 0
    for step in range(num_steps):
        # Random action
        action = env.action_space.sample()
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        print(f"Step {step + 1}:")
        print(f"  Action: {action}")
        print(f"  Reward: {reward:.4f}")
        print(f"  Selected: {info['selected_song']}")
        print(f"  Terminated: {terminated}")
        
        if terminated:
            print("\nEpisode terminated!")
            break
        
        print()
    
    print(f"Total reward: {total_reward:.4f}")
    print(f"Final playlist length: {info['playlist_length']}")
    
    # Display final playlist
    playlist = env.get_playlist()
    if playlist:
        print("\nGenerated playlist:")
        for i, track in enumerate(playlist, 1):
            print(f"  {i}. {track['name']} - {', '.join(track.get('artists', []))}")


