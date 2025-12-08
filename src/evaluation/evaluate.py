"""
Evaluation script for trained RL agent.
"""
import numpy as np
from pathlib import Path
from typing import Dict, List

from stable_baselines3 import DQN

from src.models.blend_env import BlendEnv
from src.models.env_utils import create_blend_environment
from config.config import PLAYLIST_LENGTH


def evaluate_agent(
    model_path: str,
    env: BlendEnv,
    num_episodes: int = 10,
    deterministic: bool = True
) -> Dict:
    """
    Evaluate trained agent on the environment.
    
    Args:
        model_path: Path to trained model
        env: BlendEnv instance
        num_episodes: Number of episodes to evaluate
        deterministic: Whether to use deterministic actions
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Load model
    print(f"Loading model from {model_path}...")
    model = DQN.load(model_path)
    
    episode_rewards = []
    episode_lengths = []
    playlists = []
    
    print(f"Evaluating agent for {num_episodes} episodes...")
    print()
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_steps = 0
        
        while not done:
            # Predict action
            action, _ = model.predict(obs, deterministic=deterministic)
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_steps += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_steps)
        playlists.append(env.get_playlist())
        
        print(f"Episode {episode + 1}/{num_episodes}:")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Length: {episode_steps}")
        print()
    
    # Compute metrics
    metrics = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'num_episodes': num_episodes,
        'playlists': playlists
    }
    
    return metrics


def print_evaluation_results(metrics: Dict):
    """Print evaluation results."""
    print("=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"\nEpisodes: {metrics['num_episodes']}")
    print(f"\nRewards:")
    print(f"  Mean: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Min: {metrics['min_reward']:.2f}")
    print(f"  Max: {metrics['max_reward']:.2f}")
    print(f"\nPlaylist Length:")
    print(f"  Mean: {metrics['mean_length']:.1f} ± {metrics['std_length']:.1f}")
    print()


def evaluate_playlist_quality(playlist: List[Dict], user_1_pref, user_2_pref) -> Dict:
    """
    Evaluate quality metrics for a playlist.
    
    Args:
        playlist: List of track dictionaries
        user_1_pref: User 1 preference vector
        user_2_pref: User 2 preference vector
    
    Returns:
        Dictionary with quality metrics
    """
    if not playlist:
        return {}
    
    from src.data.preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor()
    
    # Compute average satisfaction
    user_1_satisfactions = []
    user_2_satisfactions = []
    
    for track in playlist:
        song_features = preprocessor.compute_song_features_vector(track)
        sim_1 = preprocessor.compute_similarity(song_features, user_1_pref)
        sim_2 = preprocessor.compute_similarity(song_features, user_2_pref)
        user_1_satisfactions.append(sim_1)
        user_2_satisfactions.append(sim_2)
    
    avg_satisfaction_1 = np.mean(user_1_satisfactions)
    avg_satisfaction_2 = np.mean(user_2_satisfactions)
    balance = 1.0 - abs(avg_satisfaction_1 - avg_satisfaction_2)
    
    # Compute diversity
    diversity = preprocessor.compute_playlist_diversity(playlist)
    
    # Compute genre diversity (if available)
    unique_artists = set()
    for track in playlist:
        artists = track.get('artists', [])
        unique_artists.update(artists)
    
    return {
        'user_1_satisfaction': avg_satisfaction_1,
        'user_2_satisfaction': avg_satisfaction_2,
        'balance': balance,
        'diversity': diversity,
        'num_unique_artists': len(unique_artists)
    }


def main():
    """Main evaluation script."""
    model_path = Path("models/blend_dqn.zip")
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first:")
        print("  python -m src.training.train")
        return
    
    # Load user data and create environment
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
        env = create_blend_environment(
            user_1_path=str(user_1_path),
            user_2_path=str(user_2_path),
            playlist_length=PLAYLIST_LENGTH
        )
        
        # Evaluate
        metrics = evaluate_agent(
            str(model_path),
            env,
            num_episodes=5,
            deterministic=True
        )
        
        print_evaluation_results(metrics)
        
        # Show sample playlists
        if metrics['playlists']:
            print("=" * 60)
            print("Sample Playlist")
            print("=" * 60)
            sample_playlist = metrics['playlists'][0]
            for i, track in enumerate(sample_playlist, 1):
                artists = ', '.join(track.get('artists', []))
                print(f"{i}. {track.get('name', 'Unknown')} - {artists}")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


