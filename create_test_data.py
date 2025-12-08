"""
Script to create mock test data for testing the Blend environment.
This allows testing without Spotify API access.
"""
import pickle
import numpy as np
from pathlib import Path
from config.config import AUDIO_FEATURES

def create_mock_user_data(num_tracks=50, user_id="test_user_1", user_preference_type="balanced"):
    """
    Create mock user data for testing.
    
    Args:
        num_tracks: Number of tracks to generate
        user_id: Unique identifier for the user
        user_preference_type: "balanced", "high_energy", "low_energy", "acoustic", "electronic"
                             Different preference types create different musical profiles
    """
    print(f"Creating mock data for {user_id} ({user_preference_type}) with {num_tracks} tracks...")
    
    # Define preference ranges based on type
    preference_ranges = {
        "balanced": {
            'danceability': (0.4, 0.8),
            'energy': (0.4, 0.8),
            'valence': (0.4, 0.8),
            'acousticness': (0.2, 0.6),
            'tempo': (90, 140)
        },
        "high_energy": {
            'danceability': (0.6, 0.95),
            'energy': (0.7, 1.0),
            'valence': (0.6, 0.9),
            'acousticness': (0.0, 0.3),
            'tempo': (120, 180)
        },
        "low_energy": {
            'danceability': (0.2, 0.5),
            'energy': (0.2, 0.5),
            'valence': (0.2, 0.5),
            'acousticness': (0.5, 1.0),
            'tempo': (60, 100)
        },
        "acoustic": {
            'danceability': (0.3, 0.6),
            'energy': (0.3, 0.6),
            'valence': (0.4, 0.7),
            'acousticness': (0.7, 1.0),
            'tempo': (70, 110)
        },
        "electronic": {
            'danceability': (0.7, 0.95),
            'energy': (0.6, 0.95),
            'valence': (0.5, 0.8),
            'acousticness': (0.0, 0.2),
            'tempo': (120, 160)
        }
    }
    
    ranges = preference_ranges.get(user_preference_type, preference_ranges["balanced"])
    
    # Generate mock tracks with realistic audio features
    tracks = []
    for i in range(num_tracks):
        track = {
            'id': f"test_track_{user_id}_{i:04d}",
            'name': f"Test Song {i+1}",
            'artists': [f"Test Artist {i % 10 + 1}"],
            'artist_ids': [f"test_artist_{user_id}_{i % 10 + 1}"],
            'album': f"Test Album {i // 5 + 1}",
            'popularity': np.random.randint(40, 100),
            'explicit': False,
            'duration_ms': np.random.randint(150000, 300000),  # 2.5-5 minutes
            'external_url': f"https://open.spotify.com/track/test_track_{user_id}_{i:04d}",
            # Audio features with user-specific ranges
            'danceability': np.random.uniform(*ranges['danceability']),
            'energy': np.random.uniform(*ranges['energy']),
            'key': np.random.randint(0, 12),
            'loudness': np.random.uniform(-20, 0),
            'mode': np.random.randint(0, 2),
            'speechiness': np.random.uniform(0.0, 0.5),
            'acousticness': np.random.uniform(*ranges['acousticness']),
            'instrumentalness': np.random.uniform(0.0, 0.8),
            'liveness': np.random.uniform(0.0, 0.8),
            'valence': np.random.uniform(*ranges['valence']),
            'tempo': np.random.uniform(*ranges['tempo']),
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
    
    # Mock genres (different based on preference type)
    genre_map = {
        "balanced": ['pop', 'rock', 'indie', 'alternative', 'folk'],
        "high_energy": ['pop', 'electronic', 'dance', 'rock', 'hip-hop'],
        "low_energy": ['indie', 'folk', 'acoustic', 'jazz', 'ambient'],
        "acoustic": ['folk', 'acoustic', 'indie', 'country', 'singer-songwriter'],
        "electronic": ['electronic', 'dance', 'house', 'techno', 'edm']
    }
    genres = genre_map.get(user_preference_type, genre_map["balanced"])
    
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
    """Create test data files for both users."""
    print("=" * 60)
    print("Creating Mock Test Data for TWO Users")
    print("=" * 60)
    print()
    print("This creates mock data so you can test the blend system without")
    print("needing access to User 2's Spotify account.")
    print()
    
    # Create data directory if it doesn't exist
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create user 1 data (balanced/eclectic)
    print("Creating User 1 data (balanced preferences)...")
    user_1_data = create_mock_user_data(
        num_tracks=50, 
        user_id="test_user_1",
        user_preference_type="balanced"
    )
    user_1_path = data_dir / "user_1_data.pkl"
    
    with open(user_1_path, 'wb') as f:
        pickle.dump(user_1_data, f)
    
    print(f"✓ Created {user_1_path}")
    print(f"  - {user_1_data['num_tracks']} tracks")
    print(f"  - {len(user_1_data['genres'])} genres: {', '.join(user_1_data['genres'][:3])}...")
    print()
    
    # Create user 2 data (different preference type to show blending)
    print("Creating User 2 data (high-energy preferences)...")
    user_2_data = create_mock_user_data(
        num_tracks=50, 
        user_id="test_user_2",
        user_preference_type="high_energy"
    )
    user_2_path = data_dir / "user_2_data.pkl"
    
    with open(user_2_path, 'wb') as f:
        pickle.dump(user_2_data, f)
    
    print(f"✓ Created {user_2_path}")
    print(f"  - {user_2_data['num_tracks']} tracks")
    print(f"  - {len(user_2_data['genres'])} genres: {', '.join(user_2_data['genres'][:3])}...")
    print()
    
    # Validate users are different
    if user_1_data['user_id'] == user_2_data['user_id']:
        print("⚠ WARNING: Both users have the same ID!")
    else:
        print("✓ Validation: Both users are different!")
    print()
    
    print("=" * 60)
    print("Test data created successfully!")
    print("=" * 60)
    print()
    print("You can now:")
    print("1. Build candidate pool: python build_candidate_pool.py")
    print("2. Test environment: python src/models/test_env.py")
    print("3. Train model: python train_model.py")
    print()
    print("Note: This is mock data for testing. For real blends, use:")
    print("  python src/data/collect_data.py")
    print()


if __name__ == "__main__":
    main()

