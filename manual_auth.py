"""
Manual authentication helper for Spotify.
Use this if automatic browser opening doesn't work.
"""
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from config.config import (
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_REDIRECT_URI,
    SPOTIFY_SCOPE
)

def main():
    print("=" * 60)
    print("Spotify Manual Authentication")
    print("=" * 60)
    print()
    
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        print("ERROR: Spotify credentials not found!")
        print("Please set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in your .env file.")
        return
    
    print("Step 1: Getting authorization URL...")
    
    # Create OAuth manager without opening browser
    auth_manager = SpotifyOAuth(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri=SPOTIFY_REDIRECT_URI,
        scope=SPOTIFY_SCOPE,
        cache_path=".cache",
        open_browser=False  # Don't try to open browser
    )
    
    # Get the authorization URL
    auth_url = auth_manager.get_authorize_url()
    
    print("\n" + "=" * 60)
    print("Step 2: Open this URL in your browser:")
    print("=" * 60)
    print(auth_url)
    print("=" * 60)
    print()
    print("Instructions:")
    print("1. Copy the URL above")
    print("2. Paste it into your web browser (Chrome, Firefox, Edge, etc.)")
    print("3. Log in to Spotify and authorize the app")
    print("4. You'll be redirected to a page (might show 'Page not found' - that's OK)")
    print("5. Copy the FULL URL from your browser's address bar")
    print("   (It should start with: http://127.0.0.1:8000/callback?code=...)")
    print()
    
    redirect_url = input("Paste the redirect URL here: ").strip()
    
    print("\nStep 3: Processing authentication...")
    try:
        # Parse the response
        code = auth_manager.parse_response_code(redirect_url)
        token_info = auth_manager.get_access_token(code)
        
        print("\n" + "=" * 60)
        print("✓ Authentication Successful!")
        print("=" * 60)
        print(f"Token saved to: .cache")
        print()
        
        # Test the connection
        print("Testing connection...")
        sp = spotipy.Spotify(auth_manager=auth_manager)
        user = sp.current_user()
        print(f"✓ Connected as: {user['display_name']} ({user['id']})")
        print()
        print("You can now run data collection:")
        print("  python src/data/collect_data.py")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("✗ Authentication Failed!")
        print("=" * 60)
        print(f"Error: {e}")
        print()
        print("Common issues:")
        print("- The redirect URL might be incorrect (make sure to copy the FULL URL)")
        print("- The code might have expired (try again)")
        print("- Make sure your Spotify app's redirect URI matches:")
        print(f"  {SPOTIFY_REDIRECT_URI}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()



