"""
Generate a blend playlist using a trained RL model.
"""
from pathlib import Path
from typing import List, Dict
import numpy as np

from stable_baselines3 import DQN

from src.models.blend_env import BlendEnv
from src.models.env_utils import create_blend_environment
from config.config import PLAYLIST_LENGTH


def generate_blend_playlist(
    model_path: str,
    user_1_path: str = None,
    user_2_path: str = None,
    playlist_length: int = PLAYLIST_LENGTH,
    deterministic: bool = True
) -> List[Dict]:
    """
    Generate a blend playlist for two users using trained RL agent.
    
    Args:
        model_path: Path to trained model
        user_1_path: Path to user 1 data (default: data/raw/user_1_data.pkl)
        user_2_path: Path to user 2 data (default: data/raw/user_2_data.pkl)
        playlist_length: Target playlist length
        deterministic: Whether to use deterministic actions
    
    Returns:
        List of track dictionaries in the generated playlist
    """
    # Default paths
    if user_1_path is None:
        user_1_path = "data/raw/user_1_data.pkl"
    if user_2_path is None:
        user_2_path = "data/raw/user_2_data.pkl"
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = DQN.load(model_path)
    
    # Validate both user data files exist
    if not Path(user_1_path).exists():
        raise FileNotFoundError(f"User 1 data not found at {user_1_path}. Please run data collection first.")
    
    if not Path(user_2_path).exists():
        raise FileNotFoundError(
            f"User 2 data not found at {user_2_path}. "
            "The blend system requires TWO users. Please run data collection first: "
            "python src/data/collect_data.py"
        )
    
    # Create environment
    print("Creating environment...")
    env = create_blend_environment(
        user_1_path=user_1_path,
        user_2_path=user_2_path,
        playlist_length=playlist_length
    )
    
    # Generate playlist
    print(f"Generating blend playlist (length: {playlist_length})...")
    print(f"  Candidate pool size: {len(env.candidate_songs)} songs")
    obs, info = env.reset()
    done = False
    step = 0
    max_steps = playlist_length * 3  # Increased safety limit
    
    while not done and step < max_steps:
        # Get valid (non-duplicate) actions
        valid_actions = env.get_valid_actions()
        
        if not valid_actions:
            # No more valid songs - stop
            print("  No more valid songs available. Stopping.")
            break
        
        # Predict action
        action, _ = model.predict(obs, deterministic=deterministic)
        
        # Convert to int
        if isinstance(action, np.ndarray):
            action = int(action.item() if action.size > 0 else 0)
        else:
            action = int(action)
        
        # If predicted action is invalid (duplicate), pick best valid action
        if action not in valid_actions:
            # Model selected duplicate - pick best valid action instead
            best_action = valid_actions[0]
            best_score = float('-inf')
            
            # Quick evaluation of valid actions
            for candidate_action in valid_actions[:min(10, len(valid_actions))]:
                candidate_song = env.candidate_songs[candidate_action]
                song_features = env.candidate_features[candidate_action]
                sim_1 = env.preprocessor.compute_similarity(song_features, env.user_1_pref)
                sim_2 = env.preprocessor.compute_similarity(song_features, env.user_2_pref)
                score = (sim_1 + sim_2) / 2
                if score > best_score:
                    best_score = score
                    best_action = candidate_action
            action = best_action
        
        # Take step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
        
        # Debug output
        if terminated or step % 5 == 0:
            print(f"  Step {step}: Added '{info['selected_song']}' - Reward: {reward:.3f}, Playlist length: {info['playlist_length']}")
            if terminated:
                if info['playlist_length'] < playlist_length:
                    print(f"  ⚠ Episode terminated early! Reason: {'duplicate selected' if info['playlist_length'] == len(env.current_playlist) else 'unknown'}")
        
        # Check if we've reached target length
        if info.get('playlist_length', 0) >= playlist_length:
            print(f"  ✓ Reached target length of {playlist_length} songs!")
            break
    
    playlist = env.get_playlist()
    
    print(f"\nGenerated playlist with {len(playlist)} songs!")
    
    # Compute and display evaluation metrics
    from src.evaluation.evaluate import evaluate_playlist_quality
    metrics = evaluate_playlist_quality(
        playlist,
        env.user_1_pref,
        env.user_2_pref
    )
    
    if metrics:
        print("\n" + "=" * 60)
        print("Playlist Quality Metrics")
        print("=" * 60)
        print(f"User 1 Satisfaction: {metrics['user_1_satisfaction']:.3f}")
        print(f"User 2 Satisfaction: {metrics['user_2_satisfaction']:.3f}")
        print(f"Balance Score: {metrics['balance']:.3f} (1.0 = perfect balance)")
        print(f"Diversity Score: {metrics['diversity']:.3f} (higher = more diverse)")
        print(f"Unique Artists: {metrics['num_unique_artists']}/{len(playlist)}")
        print("=" * 60)
    
    return playlist


def print_playlist(playlist: List[Dict]):
    """Print playlist in a readable format."""
    print("\n" + "=" * 60)
    print("Generated Blend Playlist")
    print("=" * 60)
    
    for i, track in enumerate(playlist, 1):
        name = track.get('name', 'Unknown')
        artists = ', '.join(track.get('artists', []))
        print(f"{i:2d}. {name} - {artists}")
    
    print("=" * 60)


def main():
    """Main playlist generation script."""
    model_path = Path("models/blend_dqn.zip")
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first:")
        print("  python -m src.training.train")
        return
    
    try:
        # Try deterministic first, if it fails, try non-deterministic
        print("Trying with deterministic actions...")
        playlist = generate_blend_playlist(
            str(model_path),
            playlist_length=PLAYLIST_LENGTH,
            deterministic=True
        )
        
        # If playlist is too short, try non-deterministic
        if len(playlist) < PLAYLIST_LENGTH * 0.5:  # Less than half the target
            print(f"\nPlaylist too short ({len(playlist)}/{PLAYLIST_LENGTH}). Trying non-deterministic...")
            playlist = generate_blend_playlist(
                str(model_path),
                playlist_length=PLAYLIST_LENGTH,
                deterministic=False
            )
        
        print_playlist(playlist)
        
        # Automatically save playlist
        output_path = Path("data/processed/generated_playlist.pkl")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        import pickle
        with open(output_path, 'wb') as f:
            pickle.dump(playlist, f)
        print(f"\nPlaylist saved to {output_path}")
        
    except Exception as e:
        print(f"Error generating playlist: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

