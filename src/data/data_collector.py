"""
Data collection module for gathering user listening data from Spotify.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
import pickle
from src.api.spotify_client import SpotifyClient
from config.config import (
    TOP_TRACKS_LIMIT,
    RECENT_TRACKS_LIMIT,
    AUDIO_FEATURES
)


class DataCollector:
    """Collects and processes user data from Spotify API."""
    
    def __init__(self):
        """Initialize data collector with Spotify client."""
        self.client = SpotifyClient()
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def collect_user_data(self, user_id: str = None) -> Dict:
        """
        Collect comprehensive data for a user.
        
        Args:
            user_id: Spotify user ID (None for current authenticated user)
        
        Returns:
            Dictionary containing user's tracks, features, and preferences
        """
        print(f"Collecting data for user: {user_id or 'current user'}")
        print()
        
        # Get top tracks across different time ranges
        print("Fetching top tracks (short_term)...")
        top_tracks_short = self.client.get_user_top_tracks(
            limit=TOP_TRACKS_LIMIT,
            time_range="short_term"
        )
        
        print("Fetching top tracks (medium_term)...")
        top_tracks_medium = self.client.get_user_top_tracks(
            limit=TOP_TRACKS_LIMIT,
            time_range="medium_term"
        )
        
        print("Fetching top tracks (long_term)...")
        top_tracks_long = self.client.get_user_top_tracks(
            limit=TOP_TRACKS_LIMIT,
            time_range="long_term"
        )
        
        # Get recently played tracks
        print("Fetching recently played tracks...")
        recent_tracks = self.client.get_user_recently_played(
            limit=RECENT_TRACKS_LIMIT
        )
        
        print()
        print(f"Summary:")
        print(f"  Short-term tracks: {len(top_tracks_short)}")
        print(f"  Medium-term tracks: {len(top_tracks_medium)}")
        print(f"  Long-term tracks: {len(top_tracks_long)}")
        print(f"  Recently played: {len(recent_tracks)}")
        
        # Combine and deduplicate tracks
        all_tracks = self._combine_and_deduplicate_tracks([
            top_tracks_short,
            top_tracks_medium,
            top_tracks_long,
            recent_tracks
        ])
        
        # Extract user preferences
        user_preferences = self._extract_user_preferences(all_tracks)
        
        # Get genre information
        artist_ids = []
        for track in all_tracks:
            artist_ids.extend(track.get('artist_ids', []))
        
        unique_artist_ids = list(set(artist_ids))
        genres = self.client.get_track_genres(unique_artist_ids)
        
        user_data = {
            'user_id': user_id or self.client.get_current_user_id(),
            'tracks': all_tracks,
            'preferences': user_preferences,
            'genres': genres,
            'num_tracks': len(all_tracks)
        }
        
        print(f"Collected {len(all_tracks)} unique tracks")
        return user_data
    
    def _combine_and_deduplicate_tracks(self, track_lists: List[List[Dict]]) -> List[Dict]:
        """Combine multiple track lists and remove duplicates."""
        seen_ids = set()
        unique_tracks = []
        
        for track_list in track_lists:
            for track in track_list:
                track_id = track.get('id')
                if track_id and track_id not in seen_ids:
                    seen_ids.add(track_id)
                    unique_tracks.append(track)
        
        return unique_tracks
    
    def _extract_user_preferences(self, tracks: List[Dict]) -> Dict:
        """
        Extract user preference vector from their tracks.
        
        Returns:
            Dictionary with average audio features and genre distribution
        """
        if not tracks:
            return {}
        
        # Calculate average audio features
        feature_vectors = []
        valid_tracks = []
        
        for track in tracks:
            # Check if track has audio features (including mock features)
            # Accept tracks with either real or mock audio features
            key_features = [f for f in AUDIO_FEATURES if f not in ['key', 'mode', 'time_signature']]
            
            if any(feat in track for feat in key_features):  # Has at least some audio features
                feature_vec = []
                has_all = True
                for feat in AUDIO_FEATURES:
                    if feat == 'key':
                        continue
                    if feat in track and track[feat] is not None:
                        feature_vec.append(track[feat])
                    else:
                        has_all = False
                        break
                
                # Accept even if missing a few features (for mock features)
                if feature_vec and len(feature_vec) >= len(key_features) - 2:  # Allow 2 missing features
                    feature_vectors.append(feature_vec[:len(AUDIO_FEATURES)-1])  # Exclude key
                    valid_tracks.append(track)
        
        if not feature_vectors:
            return {}
        
        feature_array = np.array(feature_vectors)
        avg_features = np.mean(feature_array, axis=0)
        std_features = np.std(feature_array, axis=0)
        
        # Create feature dictionary
        features_to_use = [f for f in AUDIO_FEATURES if f != 'key']
        preference_features = {
            f"avg_{feat}": avg_val for feat, avg_val in zip(features_to_use, avg_features)
        }
        preference_features.update({
            f"std_{feat}": std_val for feat, std_val in zip(features_to_use, std_features)
        })
        
        # Calculate genre distribution
        artist_ids = []
        for track in valid_tracks:
            artist_ids.extend(track.get('artist_ids', []))
        
        unique_artist_ids = list(set(artist_ids))
        genres = self.client.get_track_genres(unique_artist_ids)
        
        return {
            'audio_features': preference_features,
            'preferred_genres': genres,
            'num_tracks_analyzed': len(valid_tracks)
        }
    
    def collect_two_users_data(self, user_id_1: str = None, user_id_2: str = None) -> Tuple[Dict, Dict]:
        """
        Collect data for two users.
        
        Args:
            user_id_1: First user's Spotify ID (None for current user)
            user_id_2: Second user's Spotify ID
        
        Returns:
            Tuple of (user_1_data, user_2_data)
        """
        print("Collecting data for User 1...")
        user_1_data = self.collect_user_data(user_id_1)
        
        print("\nCollecting data for User 2...")
        # Note: For second user, you'll need to handle authentication
        # For now, assuming both users can be accessed or user_id_2 is provided
        user_2_data = self.collect_user_data(user_id_2)
        
        return user_1_data, user_2_data
    
    def build_candidate_pool(self, user_1_data: Dict, user_2_data: Dict, 
                            max_songs: int = 5000) -> List[Dict]:
        """
        Build a candidate song pool from both users' preferences.
        Includes their tracks plus similar recommendations.
        
        Args:
            user_1_data: First user's data
            user_2_data: Second user's data
            max_songs: Maximum size of candidate pool
        
        Returns:
            List of candidate songs with audio features
        """
        print(f"Building candidate pool (max {max_songs} songs)...")
        
        candidate_songs = []
        seen_ids = set()
        
        # Add tracks from both users
        for track in user_1_data['tracks'] + user_2_data['tracks']:
            if track['id'] not in seen_ids:
                candidate_songs.append(track)
                seen_ids.add(track['id'])
        
        print(f"Base candidate pool: {len(candidate_songs)} songs from user tracks")
        
        # Try to get similar tracks (but don't fail if API doesn't work)
        top_tracks_user_1 = user_1_data['tracks'][:20]  # Top 20
        top_tracks_user_2 = user_2_data['tracks'][:20]
        
        similar_tracks_fetched = 0
        
        print("Attempting to fetch similar tracks for User 1...")
        for track in top_tracks_user_1:
            if len(candidate_songs) >= max_songs:
                break
            try:
                similar = self.client.search_similar_tracks(track['id'], limit=10)
                for sim_track in similar:
                    if sim_track['id'] not in seen_ids:
                        candidate_songs.append(sim_track)
                        seen_ids.add(sim_track['id'])
                        similar_tracks_fetched += 1
            except Exception as e:
                # If recommendations API fails, skip and continue with user tracks
                if "404" in str(e) or "403" in str(e):
                    print(f"  Warning: Recommendations API failed for track. Skipping similar tracks.")
                    break
                else:
                    print(f"  Warning: Error fetching similar tracks: {e}")
        
        if similar_tracks_fetched > 0:
            print(f"Attempting to fetch similar tracks for User 2...")
            for track in top_tracks_user_2:
                if len(candidate_songs) >= max_songs:
                    break
                try:
                    similar = self.client.search_similar_tracks(track['id'], limit=10)
                    for sim_track in similar:
                        if sim_track['id'] not in seen_ids:
                            candidate_songs.append(sim_track)
                            seen_ids.add(sim_track['id'])
                            similar_tracks_fetched += 1
                except Exception as e:
                    if "404" in str(e) or "403" in str(e):
                        break
                    else:
                        print(f"  Warning: Error fetching similar tracks: {e}")
        
        if similar_tracks_fetched == 0:
            print("  Note: Using only user tracks (recommendations API unavailable)")
        else:
            print(f"  Added {similar_tracks_fetched} similar tracks from recommendations")
        
        print(f"Candidate pool built: {len(candidate_songs)} songs")
        return candidate_songs[:max_songs]
    
    def save_user_data(self, user_data: Dict, filename: str):
        """Save user data to pickle file."""
        filepath = self.data_dir / filename
        with open(filepath, 'wb') as f:
            pickle.dump(user_data, f)
        print(f"User data saved to {filepath}")
    
    def load_user_data(self, filename: str) -> Dict:
        """Load user data from pickle file."""
        filepath = self.data_dir / filename
        with open(filepath, 'rb') as f:
            return pickle.load(f)

