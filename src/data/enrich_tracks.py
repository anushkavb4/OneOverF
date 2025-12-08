"""
Script to add missing audio features to existing track data.
Use this if your tracks are missing audio features.
"""
from pathlib import Path
import pickle
from src.api.spotify_client import SpotifyClient


def enrich_user_data(user_data_path: str):
    """Enrich tracks with audio features."""
    print(f"Loading user data from {user_data_path}...")
    
    with open(user_data_path, 'rb') as f:
        user_data = pickle.load(f)
    
    tracks = user_data.get('tracks', [])
    print(f"Found {len(tracks)} tracks")
    
    # Check which tracks are missing audio features
    tracks_needing_features = []
    for track in tracks:
        # Check if track has audio features
        has_features = any(key in track for key in 
                          ['danceability', 'energy', 'valence', 'tempo'])
        if not has_features:
            tracks_needing_features.append(track['id'])
    
    if not tracks_needing_features:
        print("All tracks already have audio features!")
        return user_data
    
    print(f"{len(tracks_needing_features)} tracks need audio features")
    
    # Fetch audio features
    client = SpotifyClient()
    print("Fetching audio features from Spotify API...")
    
    audio_features = client.get_track_audio_features(tracks_needing_features)
    
    # Update tracks with features
    feature_idx = 0
    updated_count = 0
    
    for track in tracks:
        if track['id'] in tracks_needing_features:
            features = audio_features[feature_idx]
            if features:
                track.update(features)
                updated_count += 1
            feature_idx += 1
    
    print(f"Updated {updated_count} tracks with audio features")
    
    # Update user preferences with new data
    from src.data.data_collector import DataCollector
    collector = DataCollector()
    user_data['preferences'] = collector._extract_user_preferences(tracks)
    
    # Save updated data
    output_path = Path(user_data_path)
    with open(output_path, 'wb') as f:
        pickle.dump(user_data, f)
    
    print(f"Saved enriched data to {output_path}")
    return user_data


def main():
    """Main script."""
    user_1_path = Path("data/raw/user_1_data.pkl")
    
    if not user_1_path.exists():
        print(f"Error: {user_1_path} not found!")
        return
    
    try:
        enrich_user_data(str(user_1_path))
        print("\nData enrichment complete!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()







