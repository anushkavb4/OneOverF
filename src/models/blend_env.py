"""
Custom Gymnasium environment for Spotify Blend problem.
The agent learns to select songs that blend two users' preferences.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from src.data.preprocessing import DataPreprocessor
from config.config import (
    PLAYLIST_LENGTH,
    REWARD_WEIGHTS,
    AUDIO_FEATURES
)


class BlendEnv(gym.Env):
    """
    Reinforcement Learning environment for creating blended playlists.
    
    State: User preferences + current playlist state
    Action: Select next song from candidate pool
    Reward: User satisfaction + diversity - repetition
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 1}
    
    def __init__(
        self,
        user_1_data: Dict,
        user_2_data: Dict,
        candidate_songs: List[Dict],
        playlist_length: int = PLAYLIST_LENGTH,
        reward_weights: Dict = None
    ):
        """
        Initialize the Blend environment.
        
        Args:
            user_1_data: First user's data (preferences, tracks)
            user_2_data: Second user's data (preferences, tracks)
            candidate_songs: Pool of candidate songs to select from
            playlist_length: Target length of playlist
            reward_weights: Weights for reward function components
        """
        super().__init__()
        
        self.user_1_data = user_1_data
        self.user_2_data = user_2_data
        self.candidate_songs = candidate_songs
        self.playlist_length = playlist_length
        self.reward_weights = reward_weights or REWARD_WEIGHTS
        
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor()
        
        # Create user preference vectors
        self.user_1_pref = self.preprocessor.create_user_preference_vector(
            user_1_data['preferences']
        )
        self.user_2_pref = self.preprocessor.create_user_preference_vector(
            user_2_data['preferences']
        )
        
        # Prepare candidate song features
        self._prepare_candidate_features()
        
        # Calculate feature dimension
        # User 1 pref + User 2 pref + playlist state features
        num_audio_features = len([f for f in AUDIO_FEATURES if f not in ['key', 'mode']])
        num_playlist_features = 4  # length, diversity, avg_energy, avg_valence
        
        state_dim = (num_audio_features * 2) + num_playlist_features
        
        # Define observation space (state space)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )
        
        # Define action space (index of song in candidate pool)
        self.action_space = spaces.Discrete(len(self.candidate_songs))
        
        # Initialize episode state
        self.current_playlist = []
        self.current_playlist_tracks = []  # Track dicts for computing features
        self.step_count = 0
        
    def _prepare_candidate_features(self):
        """Precompute feature vectors for all candidate songs."""
        self.candidate_features = []
        valid_indices = []
        
        for idx, song in enumerate(self.candidate_songs):
            # Check if song has at least the key audio features
            # (not all features may be present, especially key/mode)
            key_features = [f for f in AUDIO_FEATURES if f not in ['key', 'mode']]
            has_key_features = all(feat in song and song[feat] is not None 
                                   for feat in key_features)
            
            if has_key_features:
                try:
                    features = self.preprocessor.compute_song_features_vector(song)
                    self.candidate_features.append(features)
                    valid_indices.append(idx)
                except Exception as e:
                    # Skip songs that can't be processed
                    print(f"Warning: Skipping song {song.get('name', 'unknown')}: {e}")
                    continue
        
        if not valid_indices:
            raise ValueError(
                "No valid candidate songs found! All songs are missing required audio features. "
                "Make sure your tracks have audio features from Spotify API."
            )
        
        # Filter candidate songs to only valid ones
        self.candidate_songs = [self.candidate_songs[i] for i in valid_indices]
        self.candidate_features = np.array(self.candidate_features)
        
        print(f"Prepared {len(self.candidate_songs)} valid candidate songs")
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state representation.
        
        Returns:
            State vector: [user_1_pref, user_2_pref, playlist_state]
        """
        # Compute playlist features
        playlist_features = self._compute_playlist_features()
        
        # Create state vector
        state = self.preprocessor.create_state_representation(
            self.user_1_pref,
            self.user_2_pref,
            self.current_playlist,
            playlist_features
        )
        
        return state.astype(np.float32)
    
    def _compute_playlist_features(self) -> Dict:
        """Compute features of current playlist."""
        if not self.current_playlist_tracks:
            return {
                'diversity': 0.0,
                'avg_energy': 0.5,
                'avg_valence': 0.5
            }
        
        # Compute diversity
        diversity = self.preprocessor.compute_playlist_diversity(
            self.current_playlist_tracks
        )
        
        # Compute average audio features
        energy_values = []
        valence_values = []
        
        for track in self.current_playlist_tracks:
            if 'energy' in track and track['energy'] is not None:
                energy_values.append(track['energy'])
            if 'valence' in track and track['valence'] is not None:
                valence_values.append(track['valence'])
        
        avg_energy = np.mean(energy_values) if energy_values else 0.5
        avg_valence = np.mean(valence_values) if valence_values else 0.5
        
        return {
            'diversity': float(diversity),
            'avg_energy': float(avg_energy),
            'avg_valence': float(avg_valence)
        }
    
    def _compute_reward(self, selected_song: Dict, action: int) -> float:
        """
        Compute reward for selecting a song.
        
        Args:
            selected_song: The selected song dictionary
            action: Action index (song index)
        
        Returns:
            Reward value
        """
        # Get song features
        song_features = self.candidate_features[action]
        
        # User satisfaction: similarity to both users
        similarity_user_1 = self.preprocessor.compute_similarity(
            song_features, self.user_1_pref
        )
        similarity_user_2 = self.preprocessor.compute_similarity(
            song_features, self.user_2_pref
        )
        
        # Blend satisfaction: how well it satisfies both users
        avg_satisfaction = (similarity_user_1 + similarity_user_2) / 2
        
        # Balance: ensure it's not too biased toward one user
        balance = 1.0 - abs(similarity_user_1 - similarity_user_2)
        
        user_satisfaction = avg_satisfaction * 0.7 + balance * 0.3
        
        # Diversity bonus: reward variety in playlist
        diversity = self._compute_playlist_features()['diversity']
        diversity_bonus = diversity
        
        # Repetition penalty: penalize selecting songs already in playlist
        repetition_penalty = 0.0
        if selected_song['id'] in self.current_playlist:
            repetition_penalty = -1.0  # Strong penalty for duplicates
        
        # Combine rewards
        reward = (
            self.reward_weights['user_satisfaction_alpha'] * user_satisfaction +
            self.reward_weights['diversity_beta'] * diversity_bonus +
            self.reward_weights['repetition_penalty_gamma'] * repetition_penalty
        )
        
        # Bonus for progress: reward longer playlists
        progress_bonus = len(self.current_playlist) * 0.01  # Small bonus per song
        reward += progress_bonus
        
        return float(reward)
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to initial state.
        
        Args:
            seed: Random seed
            options: Optional configuration
        
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        # Reset episode state
        self.current_playlist = []
        self.current_playlist_tracks = []
        self.step_count = 0
        
        # Get initial state
        observation = self._get_state()
        info = {
            'playlist_length': 0,
            'episode_step': 0
        }
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Index of song to select from candidate pool
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Validate action
        if action < 0 or action >= len(self.candidate_songs):
            action = 0  # Default to first song if invalid
        
        # Get selected song
        selected_song = self.candidate_songs[action]
        
        # Check for duplicate (terminate episode if duplicate selected)
        terminated = False
        if selected_song['id'] in self.current_playlist:
            # Penalty for duplicate (configurable)
            duplicate_penalty = self.reward_weights.get('duplicate_penalty', -2.0)
            reward = duplicate_penalty
            terminated = True
        else:
            # Add song to playlist
            self.current_playlist.append(selected_song['id'])
            self.current_playlist_tracks.append(selected_song)
            
            # Compute reward
            reward = self._compute_reward(selected_song, action)
            
            # Check if playlist is complete
            self.step_count += 1
            if self.step_count >= self.playlist_length:
                terminated = True
        
        # Get new state
        observation = self._get_state()
        
        # Truncated (not used for now, but required by Gymnasium)
        truncated = False
        
        # Info dict
        info = {
            'playlist_length': len(self.current_playlist),
            'episode_step': self.step_count,
            'selected_song': selected_song['name'],
            'selected_artists': ', '.join(selected_song.get('artists', []))
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self, mode: str = "human"):
        """
        Render the environment.
        
        Args:
            mode: Render mode ('human' or 'rgb_array')
        """
        if mode == "human":
            print(f"\n=== Episode Step {self.step_count} ===")
            print(f"Playlist length: {len(self.current_playlist)}/{self.playlist_length}")
            
            if self.current_playlist_tracks:
                print("\nRecent songs in playlist:")
                recent = self.current_playlist_tracks[-5:]
                for i, track in enumerate(recent, 1):
                    print(f"  {i}. {track['name']} - {', '.join(track.get('artists', []))}")
    
    def get_playlist(self) -> List[Dict]:
        """Get the current playlist."""
        return self.current_playlist_tracks.copy()

