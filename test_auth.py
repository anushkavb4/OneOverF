"""Test Spotify authentication and API access."""
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from config.config import (
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_REDIRECT_URI,
    SPOTIFY_SCOPE
)

def main():
    print("Testing Spotify Authentication...")
    print(f"Client ID: {SPOTIFY_CLIENT_ID[:10]}..." if SPOTIFY_CLIENT_ID else "NOT SET")
    print(f"Redirect URI: {SPOTIFY_REDIRECT_URI}")
    print(f"Scope: {SPOTIFY_SCOPE}")
    print()
    
    try:
        sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
            redirect_uri=SPOTIFY_REDIRECT_URI,
            scope=SPOTIFY_SCOPE,
            open_browser=True
        ))
        
        # Test user info
        user = sp.current_user()
        print(f"[OK] Authenticated as: {user['display_name']} ({user['id']})")
        
        # Test getting top tracks (this works)
        print("\nTesting top tracks API...")
        results = sp.current_user_top_tracks(limit=5)
        print(f"[OK] Retrieved {len(results['items'])} top tracks")
        
        # Test audio features - try a single track first
        if results['items']:
            track_id = results['items'][0]['id']
            print(f"\nTesting audio features API for track: {results['items'][0]['name']}")
            print(f"Track ID: {track_id}")
            
            try:
                features = sp.audio_features([track_id])
                if features and features[0]:
                    print(f"[OK] Audio features retrieved!")
                    print(f"  Danceability: {features[0].get('danceability')}")
                else:
                    print("[ERROR] Audio features returned None")
            except Exception as e:
                print(f"[ERROR] Failed to get audio features: {e}")
                print(f"\nThe issue is that audio-features endpoint is returning 403.")
                print("This usually means:")
                print("  1. The token doesn't have proper permissions")
                print("  2. Audio features API might require different authentication")
                print("\nNOTE: Audio features should work without special scopes.")
                print("Try deleting .cache file and re-authenticating.")
        
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()







