"""
Data preprocessing module for preparing data for RL training.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pickle
from config.config import AUDIO_FEATURES


class DataPreprocessor:
    """Preprocesses song and user data for RL model training."""
    
    def __init__(self):
        """Initialize preprocessor."""
        self.data_dir = Path("data/processed")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def prepare_song_features(self, tracks: List[Dict]) -> pd.DataFrame:
        """
        Convert tracks to DataFrame with normalized features.
        
        Args:
            tracks: List of track dictionaries with audio features
        
        Returns:
            DataFrame with normalized song features
        """
        # Extract features for each track
        song_data = []
        
        for track in tracks:
            if not all(feat in track for feat in AUDIO_FEATURES):
                continue
            
            song_info = {
                'track_id': track['id'],
                'name': track['name'],
                'artists': ', '.join(track.get('artists', [])),
                'popularity': track.get('popularity', 0)
            }
            
            # Add audio features
            for feat in AUDIO_FEATURES:
                value = track.get(feat)
                if value is None:
                    # Handle None values with defaults
                    if feat == 'key':
                        value = -1  # Missing key
                    elif feat == 'mode':
                        value = 0
                    else:
                        value = 0.0
                song_info[feat] = value
            
            song_data.append(song_info)
        
        df = pd.DataFrame(song_data)
        
        # Normalize numeric features (excluding key, mode, and popularity)
        numeric_features = [f for f in AUDIO_FEATURES 
                           if f not in ['key', 'mode']]
        numeric_features.append('popularity')
        
        # Normalize features to [0, 1] range
        for feat in numeric_features:
            if feat in df.columns:
                min_val = df[feat].min()
                max_val = df[feat].max()
                if max_val != min_val:
                    df[f'{feat}_normalized'] = (df[feat] - min_val) / (max_val - min_val)
                else:
                    df[f'{feat}_normalized'] = 0.0
        
        return df
    
    def create_user_preference_vector(self, user_preferences: Dict) -> np.ndarray:
        """
        Create a user preference vector from their preferences.
        
        Args:
            user_preferences: Dictionary with user preferences
        
        Returns:
            Normalized preference vector
        """
        audio_features = user_preferences.get('audio_features', {})
        
        # Extract average features
        avg_features = []
        feature_order = [f for f in AUDIO_FEATURES if f not in ['key', 'mode']]
        
        for feat in feature_order:
            avg_key = f'avg_{feat}'
            if avg_key in audio_features:
                avg_features.append(audio_features[avg_key])
            else:
                avg_features.append(0.0)
        
        # Normalize the vector
        vector = np.array(avg_features)
        min_val = vector.min()
        max_val = vector.max()
        
        if max_val != min_val:
            vector = (vector - min_val) / (max_val - min_val)
        
        return vector
    
    def create_state_representation(self, 
                                   user_1_pref: np.ndarray,
                                   user_2_pref: np.ndarray,
                                   current_playlist: List[str],
                                   playlist_features: Optional[Dict] = None) -> np.ndarray:
        """
        Create state representation for RL agent.
        
        Args:
            user_1_pref: User 1 preference vector
            user_2_pref: User 2 preference vector
            current_playlist: List of track IDs in current playlist
            playlist_features: Optional dictionary with playlist stats
        
        Returns:
            State vector concatenating user preferences and playlist state
        """
        # User preference vectors
        state = np.concatenate([user_1_pref, user_2_pref])
        
        # Playlist state features
        playlist_length = len(current_playlist)
        playlist_length_normalized = playlist_length / 30.0  # Normalize by target length
        
        state = np.append(state, playlist_length_normalized)
        
        # Add playlist features if provided
        if playlist_features:
            diversity = playlist_features.get('diversity', 0.0)
            avg_energy = playlist_features.get('avg_energy', 0.5)
            avg_valence = playlist_features.get('avg_valence', 0.5)
            
            state = np.append(state, [diversity, avg_energy, avg_valence])
        else:
            # Default values if no playlist features
            state = np.append(state, [0.0, 0.5, 0.5])
        
        return state
    
    def compute_song_features_vector(self, track: Dict) -> np.ndarray:
        """
        Convert a single track to feature vector.
        
        Args:
            track: Track dictionary with audio features
        
        Returns:
            Normalized feature vector
        """
        features = []
        feature_order = [f for f in AUDIO_FEATURES if f not in ['key', 'mode']]
        
        for feat in feature_order:
            value = track.get(feat, 0.0)
            if value is None:
                value = 0.0
            features.append(value)
        
        vector = np.array(features)
        
        # Normalize
        min_val = vector.min()
        max_val = vector.max()
        
        if max_val != min_val:
            vector = (vector - min_val) / (max_val - min_val)
        
        return vector
    
    def compute_similarity(self, song_features: np.ndarray, 
                          user_pref: np.ndarray) -> float:
        """
        Compute similarity between song and user preference.
        
        Args:
            song_features: Song feature vector
            user_pref: User preference vector
        
        Returns:
            Similarity score [0, 1]
        """
        # Cosine similarity
        dot_product = np.dot(song_features, user_pref)
        norm_song = np.linalg.norm(song_features)
        norm_user = np.linalg.norm(user_pref)
        
        if norm_song == 0 or norm_user == 0:
            return 0.0
        
        similarity = dot_product / (norm_song * norm_user)
        
        # Normalize to [0, 1]
        similarity = (similarity + 1) / 2
        
        return similarity
    
    def compute_playlist_diversity(self, playlist_tracks: List[Dict]) -> float:
        """
        Compute diversity score for a playlist.
        
        Args:
            playlist_tracks: List of track dictionaries
        
        Returns:
            Diversity score [0, 1]
        """
        if len(playlist_tracks) < 2:
            return 0.0
        
        # Compute pairwise distances between tracks
        feature_vectors = []
        for track in playlist_tracks:
            if all(feat in track for feat in AUDIO_FEATURES):
                vec = self.compute_song_features_vector(track)
                feature_vectors.append(vec)
        
        if len(feature_vectors) < 2:
            return 0.0
        
        # Compute average pairwise cosine distance
        distances = []
        for i in range(len(feature_vectors)):
            for j in range(i + 1, len(feature_vectors)):
                vec1 = feature_vectors[i]
                vec2 = feature_vectors[j]
                
                # Cosine distance
                dot = np.dot(vec1, vec2)
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                
                if norm1 > 0 and norm2 > 0:
                    similarity = dot / (norm1 * norm2)
                    distance = 1 - similarity
                    distances.append(distance)
        
        if not distances:
            return 0.0
        
        # Diversity is average distance
        diversity = np.mean(distances)
        
        return float(diversity)
    
    def save_preprocessed_data(self, data: Dict, filename: str):
        """Save preprocessed data to file."""
        filepath = self.data_dir / filename
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Preprocessed data saved to {filepath}")
    
    def load_preprocessed_data(self, filename: str) -> Dict:
        """Load preprocessed data from file."""
        filepath = self.data_dir / filename
        with open(filepath, 'rb') as f:
            return pickle.load(f)







