"""
Spotify API client for fetching user data and track information.
"""
import spotipy
from spotipy.oauth2 import SpotifyOAuth, SpotifyClientCredentials
import pandas as pd
from typing import List, Dict, Optional
from config.config import (
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_REDIRECT_URI,
    SPOTIFY_SCOPE
)


class SpotifyClient:
    """Wrapper class for Spotify API interactions."""
    
    def __init__(self, cache_path: str = ".cache"):
        """
        Initialize Spotify client with OAuth.
        
        Args:
            cache_path: Path to store authentication token cache
        """
        if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
            raise ValueError(
                "Spotify credentials not found. Please set SPOTIFY_CLIENT_ID "
                "and SPOTIFY_CLIENT_SECRET in your .env file."
            )
        
        # User-specific client (for user data like top tracks)
        # Try to open browser, but don't fail if it doesn't work
        try:
            import webbrowser
            # Try to open browser, but catch any errors
            self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
                client_id=SPOTIFY_CLIENT_ID,
                client_secret=SPOTIFY_CLIENT_SECRET,
                redirect_uri=SPOTIFY_REDIRECT_URI,
                scope=SPOTIFY_SCOPE,
                cache_path=cache_path,
                open_browser=True  # Try to open browser for auth
            ))
        except Exception as e:
            # If browser opening fails, try without it and print URL manually
            print(f"\n⚠ Browser didn't open automatically. You'll need to open the URL manually.")
            print(f"Error: {e}\n")
            self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
                client_id=SPOTIFY_CLIENT_ID,
                client_secret=SPOTIFY_CLIENT_SECRET,
                redirect_uri=SPOTIFY_REDIRECT_URI,
                scope=SPOTIFY_SCOPE,
                cache_path=cache_path,
                open_browser=False  # Don't try to open browser
            ))
            # Get the auth URL manually
            auth_url = self.sp.auth_manager.get_authorize_url()
            print("=" * 60)
            print("Please open this URL in your browser to authenticate:")
            print("=" * 60)
            print(auth_url)
            print("=" * 60)
            print("\nAfter authorizing, you'll be redirected to a page.")
            print("Copy the FULL URL from your browser's address bar and paste it here:")
            response = input("\nPaste the redirect URL here: ").strip()
            try:
                code = self.sp.auth_manager.parse_response_code(response)
                token_info = self.sp.auth_manager.get_access_token(code)
                print("✓ Authentication successful!")
            except Exception as auth_error:
                print(f"✗ Authentication failed: {auth_error}")
                raise
        
        # Public API client (for audio features - doesn't need user auth)
        # Use client credentials for public endpoints
        try:
            self.public_sp = spotipy.Spotify(
                client_credentials_manager=SpotifyClientCredentials(
                    client_id=SPOTIFY_CLIENT_ID,
                    client_secret=SPOTIFY_CLIENT_SECRET
                )
            )
        except Exception:
            # Fallback to user auth if client credentials fails
            self.public_sp = self.sp
    
    def get_user_top_tracks(self, limit: int = 50, time_range: str = "medium_term") -> List[Dict]:
        """
        Get user's top tracks.
        
        Args:
            limit: Number of tracks to retrieve (max 50)
            time_range: 'short_term', 'medium_term', or 'long_term'
        
        Returns:
            List of track dictionaries with full track information
        """
        try:
            results = self.sp.current_user_top_tracks(limit=limit, time_range=time_range)
            tracks = results.get('items', [])
            
            if not tracks:
                print(f"Warning: No top tracks returned for {time_range}")
                print(f"  This might mean you haven't listened to enough music yet, or Spotify doesn't have enough data.")
                return []
            
            print(f"  Found {len(tracks)} top tracks for {time_range}")
            
            # Fetch full track details including audio features
            track_ids = [track['id'] for track in tracks]
            audio_features = self.get_track_audio_features(track_ids)
            
            # Combine track info with audio features
            enriched_tracks = []
            tracks_without_features = 0
            
            # Create mock audio features if API fails
            create_mock_features = not any(f for f in audio_features if f)
            
            if create_mock_features:
                print(f"  Warning: Audio features API failed. Using mock features based on track metadata.")
            
            for track, features in zip(tracks, audio_features):
                track_data = {
                    'id': track['id'],
                    'name': track['name'],
                    'artists': [artist['name'] for artist in track['artists']],
                    'artist_ids': [artist['id'] for artist in track['artists']],
                    'album': track['album']['name'],
                    'popularity': track['popularity'],
                    'explicit': track.get('explicit', False),
                    'duration_ms': track['duration_ms'],
                    'external_url': track.get('external_urls', {}).get('spotify', '')
                }
                
                if features:  # Track has real audio features
                    track_data.update(features)
                elif create_mock_features:
                    # Create mock audio features based on popularity and duration
                    # This allows testing without real audio features
                    popularity_norm = track_data['popularity'] / 100.0
                    duration_minutes = track_data['duration_ms'] / 60000.0
                    
                    # Generate reasonable mock values
                    track_data.update({
                        'danceability': 0.5 + (popularity_norm * 0.3),  # Popular songs tend to be more danceable
                        'energy': 0.4 + (popularity_norm * 0.4),
                        'key': 0,
                        'loudness': -10.0 - (popularity_norm * 10.0),
                        'mode': 1,
                        'speechiness': 0.05,
                        'acousticness': 0.5 - (popularity_norm * 0.4),
                        'instrumentalness': 0.1,
                        'liveness': 0.2,
                        'valence': 0.5 + (popularity_norm * 0.3),
                        'tempo': 120.0,
                        'duration_ms': track_data['duration_ms'],
                        'time_signature': 4,
                        '_mock_features': True  # Flag to indicate these are mock
                    })
                    tracks_without_features += 1
                else:
                    tracks_without_features += 1
                    continue  # Skip tracks without features if not creating mocks
                
                enriched_tracks.append(track_data)
            
            if tracks_without_features > 0 and not create_mock_features:
                print(f"  Warning: {tracks_without_features} tracks skipped (no audio features)")
            
            print(f"  Returning {len(enriched_tracks)} tracks ({'with mock features' if create_mock_features else 'with audio features'})")
            return enriched_tracks
        except Exception as e:
            error_msg = str(e)
            if '403' in error_msg or '401' in error_msg:
                print("\n" + "=" * 60)
                print("Authentication Error (403/401)")
                print("=" * 60)
                print("Your Spotify authentication token has expired or is invalid.")
                print("\nTo fix this:")
                print("1. Run: python clear_spotify_cache.py")
                print("2. Then run collect_data.py again")
                print("   (You'll be prompted to authenticate in your browser)")
                print("=" * 60)
            raise
    
    def get_track_audio_features(self, track_ids: List[str]) -> List[Optional[Dict]]:
        """
        Get audio features for multiple tracks.
        Uses public API client (client credentials) first, falls back to user auth.
        
        Args:
            track_ids: List of Spotify track IDs
        
        Returns:
            List of audio feature dictionaries
        """
        # Spotify API allows max 100 tracks per request
        all_features = []
        for i in range(0, len(track_ids), 100):
            batch = track_ids[i:i+100]
            try:
                # Try public API client first (client credentials)
                features = self.public_sp.audio_features(batch)
                # Filter out None values (tracks without features)
                if features:
                    all_features.extend([f for f in features if f is not None])
                    continue
            except Exception as e1:
                # If public client fails, try user auth client
                try:
                    features = self.sp.audio_features(batch)
                    if features:
                        all_features.extend([f for f in features if f is not None])
                        continue
                except Exception as e2:
                    error_msg = str(e1) + " / " + str(e2)
                    if "403" in error_msg or "401" in error_msg:
                        print(f"Warning: Error fetching audio features for batch {i//100 + 1}: {error_msg}")
                        print(f"  Both public and user auth failed. This might be an app configuration issue.")
                    else:
                        print(f"Warning: Error fetching audio features for batch {i//100 + 1}: {error_msg}")
                    # Add None placeholders for failed batch
                    all_features.extend([None] * len(batch))
        
        return all_features
    
    def get_user_recently_played(self, limit: int = 50) -> List[Dict]:
        """
        Get user's recently played tracks.
        
        Args:
            limit: Number of tracks to retrieve (max 50)
        
        Returns:
            List of track dictionaries with audio features
        """
        results = self.sp.current_user_recently_played(limit=limit)
        tracks = []
        
        for item in results.get('items', []):
            track = item['track']
            track_data = {
                'id': track['id'],
                'name': track['name'],
                'artists': [artist['name'] for artist in track['artists']],
                'artist_ids': [artist['id'] for artist in track['artists']],
                'album': track['album']['name'],
                'popularity': track['popularity'],
                'duration_ms': track['duration_ms'],
                'played_at': item['played_at']
            }
            tracks.append(track_data)
        
        # Get audio features for these tracks
        track_ids = [t['id'] for t in tracks]
        audio_features = self.get_track_audio_features(track_ids)
        
        # Enrich tracks with audio features
        enriched_tracks = []
        for track, features in zip(tracks, audio_features):
            if features:
                track.update(features)
                enriched_tracks.append(track)
            # Skip tracks without features
        
        return enriched_tracks
    
    def search_similar_tracks(self, track_id: str, limit: int = 20) -> List[Dict]:
        """
        Search for tracks similar to a given track.
        Uses Spotify's recommendations endpoint.
        
        Args:
            track_id: Spotify track ID to find similar tracks for
            limit: Number of recommendations (max 100)
        
        Returns:
            List of recommended track dictionaries
        """
        # Skip API call for mock/test track IDs
        if track_id.startswith('test_track_') or not track_id.startswith('spotify:track:'):
            # This is a mock track ID, can't use Spotify API
            return []
        
        try:
            recommendations = self.sp.recommendations(
                seed_tracks=[track_id],
                limit=min(limit, 100)
            )
        except Exception as e:
            # If API fails, return empty list instead of raising
            error_str = str(e)
            if "400" in error_str or "Unsupported URL" in error_str:
                # Invalid track ID or API issue
                return []
            raise
        
        tracks = recommendations.get('tracks', [])
        track_ids = [track['id'] for track in tracks]
        audio_features = self.get_track_audio_features(track_ids)
        
        enriched_tracks = []
        for track, features in zip(tracks, audio_features):
            if features:
                track_data = {
                    'id': track['id'],
                    'name': track['name'],
                    'artists': [artist['name'] for artist in track['artists']],
                    'album': track['album']['name'],
                    'popularity': track['popularity'],
                    'duration_ms': track['duration_ms'],
                    **features
                }
                enriched_tracks.append(track_data)
        
        return enriched_tracks
    
    def get_track_genres(self, artist_ids: List[str]) -> List[str]:
        """
        Get genres associated with artists.
        
        Args:
            artist_ids: List of Spotify artist IDs
        
        Returns:
            List of unique genres
        """
        all_genres = set()
        
        # Process in batches of 50 (API limit)
        for i in range(0, len(artist_ids), 50):
            batch = artist_ids[i:i+50]
            artists = self.sp.artists(batch)
            
            for artist in artists['artists']:
                all_genres.update(artist.get('genres', []))
        
        return list(all_genres)
    
    def get_current_user_id(self) -> str:
        """Get the current authenticated user's Spotify ID."""
        user_info = self.sp.current_user()
        return user_info['id']

