"""Debug script to test Spotify API connection and data collection."""
from src.api.spotify_client import SpotifyClient
from src.data.data_collector import DataCollector

def main():
    print("=" * 60)
    print("Spotify API Connection Test")
    print("=" * 60)
    print()
    
    try:
        # Test client initialization
        print("1. Testing Spotify client initialization...")
        client = SpotifyClient()
        print("   [OK] Client initialized")
        
        # Test getting user info
        print("\n2. Testing user authentication...")
        user_id = client.get_current_user_id()
        print(f"   [OK] Authenticated as user: {user_id}")
        
        # Test getting top tracks
        print("\n3. Testing top tracks API...")
        tracks = client.get_user_top_tracks(limit=5, time_range="medium_term")
        print(f"   [OK] Retrieved {len(tracks)} tracks")
        
        if tracks:
            print(f"   Sample track: {tracks[0]['name']} by {', '.join(tracks[0]['artists'])}")
            print(f"   Has audio features: {'danceability' in tracks[0]}")
        
        # Test audio features
        if tracks:
            print("\n4. Testing audio features API...")
            track_id = tracks[0]['id']
            features = client.get_track_audio_features([track_id])
            if features and features[0]:
                print(f"   [OK] Retrieved audio features")
                print(f"   Sample: danceability={features[0].get('danceability', 'N/A')}")
            else:
                print(f"   [ERROR] Failed to retrieve audio features")
        
        # Test full collection
        print("\n5. Testing full data collection...")
        collector = DataCollector()
        user_data = collector.collect_user_data()
        
        print(f"\n{'=' * 60}")
        print("Results:")
        print(f"{'=' * 60}")
        print(f"Total unique tracks: {user_data['num_tracks']}")
        print(f"Genres: {len(user_data.get('genres', []))}")
        
        if user_data['num_tracks'] == 0:
            print("\n[WARNING] No tracks collected!")
            print("\nPossible reasons:")
            print("  1. Your account doesn't have enough listening history")
            print("  2. Spotify API permissions issue")
            print("  3. All tracks were filtered out (missing audio features)")
            print("\nTry:")
            print("  - Listen to more music on Spotify")
            print("  - Check Spotify Developer Dashboard for API permissions")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

