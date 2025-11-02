"""
Script to create mock test data for testing the Blend environment.
This allows testing without Spotify API access.
"""
import pickle
import numpy as np
from pathlib import Path
from config.config import AUDIO_FEATURES

def create_mock_user_data(num_tracks=50, user_id="test_user_1"):
    """Create mock user data for testing."""
    print(f"Creating mock data for {user_id} with {num_tracks} tracks...")
    
    # Generate mock tracks with realistic audio features
    tracks = []
    for i in range(num_tracks):
        track = {
            'id': f"test_track_{i:04d}",
            'name': f"Test Song {i+1}",
            'artists': [f"Test Artist {i % 10 + 1}"],
            'artist_ids': [f"test_artist_{i % 10 + 1}"],
            'album': f"Test Album {i // 5 + 1}",
            'popularity': np.random.randint(40, 100),
            'explicit': False,
            'duration_ms': np.random.randint(150000, 300000),  # 2.5-5 minutes
            'external_url': f"https://open.spotify.com/track/test_track_{i:04d}",
            # Audio features with realistic ranges
            'danceability': np.random.uniform(0.3, 0.9),
            'energy': np.random.uniform(0.2, 1.0),
            'key': np.random.randint(0, 12),
            'loudness': np.random.uniform(-20, 0),
            'mode': np.random.randint(0, 2),
            'speechiness': np.random.uniform(0.0, 0.5),
            'acousticness': np.random.uniform(0.0, 1.0),
            'instrumentalness': np.random.uniform(0.0, 0.8),
            'liveness': np.random.uniform(0.0, 0.8),
            'valence': np.random.uniform(0.0, 1.0),
            'tempo': np.random.uniform(60, 180),
        }
        tracks.append(track)
    
    # Generate preferences
    features_to_use = [f for f in AUDIO_FEATURES if f != 'key']
    feature_values = [[t[f] for f in features_to_use] for t in tracks]
    feature_array = np.array(feature_values)
    avg_features = np.mean(feature_array, axis=0)
    std_features = np.std(feature_array, axis=0)
    
    preference_features = {
        f"avg_{feat}": float(avg_val) for feat, avg_val in zip(features_to_use, avg_features)
    }
    preference_features.update({
        f"std_{feat}": float(std_val) for feat, std_val in zip(features_to_use, std_features)
    })
    
    # Mock genres
    genres = ['pop', 'rock', 'electronic', 'indie', 'alternative']
    
    user_data = {
        'user_id': user_id,
        'tracks': tracks,
        'preferences': {
            'audio_features': preference_features,
            'preferred_genres': genres,
            'num_tracks_analyzed': num_tracks
        },
        'genres': genres,
        'num_tracks': num_tracks
    }
    
    return user_data


def main():
    """Create test data files."""
    print("=" * 60)
    print("Creating Mock Test Data")
    print("=" * 60)
    print()
    
    # Create data directory if it doesn't exist
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create user 1 data
    user_1_data = create_mock_user_data(num_tracks=50, user_id="test_user_1")
    user_1_path = data_dir / "user_1_data.pkl"
    
    with open(user_1_path, 'wb') as f:
        pickle.dump(user_1_data, f)
    
    print(f"Created {user_1_path}")
    print(f"  - {user_1_data['num_tracks']} tracks")
    print(f"  - {len(user_1_data['genres'])} genres")
    print()
    
    print("=" * 60)
    print("Test data created successfully!")
    print("=" * 60)
    print()
    print("You can now run test_env.py:")
    print("  $env:PYTHONPATH = \".\"")
    print("  .\\venv\\Scripts\\python.exe src/models/test_env.py")
    print()


if __name__ == "__main__":
    main()

