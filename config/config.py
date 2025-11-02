"""
Configuration file for Spotify API and RL model parameters.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Spotify API Credentials
SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")

# Spotify API Settings
SPOTIFY_REDIRECT_URI = "http://127.0.0.1:8000/callback"
SPOTIFY_SCOPE = "user-top-read user-read-recently-played user-library-read playlist-read-private"

# Data Collection Settings
TOP_TRACKS_LIMIT = 50  # Number of top tracks to fetch per user
RECENT_TRACKS_LIMIT = 50  # Number of recently played tracks

# RL Model Parameters
PLAYLIST_LENGTH = 30  # Target length of blend playlist
MAX_CANDIDATE_SONGS = 5000  # Maximum candidate songs pool size

# Reward Function Weights
REWARD_WEIGHTS = {
    "user_satisfaction_alpha": 0.7,  # Weight for user satisfaction (increased)
    "diversity_beta": 0.2,            # Weight for diversity bonus
    "repetition_penalty_gamma": 0.1,  # Weight for repetition penalty
    "duplicate_penalty": -2.0         # Penalty for selecting duplicate (reduced from -10.0)
}

# Training Parameters
TRAINING_TIMESTEPS = 200000  # Increased from 50K for better learning
LEARNING_RATE = 0.0003       # Increased learning rate
EXPLORATION_INITIAL_EPS = 1.0
EXPLORATION_FINAL_EPS = 0.02  # Lower final epsilon for more exploitation
EXPLORATION_FRACTION = 0.3    # 30% of training for exploration (increased)

# Audio Features to Use
AUDIO_FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms"
]

# Genre Features
USE_GENRE_FEATURES = True

