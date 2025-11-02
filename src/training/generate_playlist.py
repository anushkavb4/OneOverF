"""
Generate a blend playlist using a trained RL model.
"""
from pathlib import Path
from typing import List, Dict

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
    
    # Create environment
    print("Creating environment...")
    env = create_blend_environment(
        user_1_path=user_1_path,
        user_2_path=user_2_path if Path(user_2_path).exists() else None,
        playlist_length=playlist_length
    )
    
    # Generate playlist
    print(f"Generating blend playlist (length: {playlist_length})...")
    obs, info = env.reset()
    done = False
    step = 0
    max_steps = playlist_length * 3  # Increased safety limit
    
    while not done and step < max_steps:
        # Predict action
        action, _ = model.predict(obs, deterministic=deterministic)
        
        # Take step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
        
        if step % 5 == 0:
            print(f"  Added {info['playlist_length']} songs...")
        
        # Check if we've reached target length
        if info.get('playlist_length', 0) >= playlist_length:
            print(f"  Reached target length of {playlist_length} songs!")
            break
    
    playlist = env.get_playlist()
    
    print(f"\nGenerated playlist with {len(playlist)} songs!")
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
        playlist = generate_blend_playlist(
            str(model_path),
            playlist_length=PLAYLIST_LENGTH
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

