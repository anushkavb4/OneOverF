# Spotify Blend - Reinforcement Learning Edition

A machine learning project that replicates Spotify's Blend feature using Reinforcement Learning to create personalized playlists that blend two users' music preferences.

## Overview

This project uses Reinforcement Learning (specifically Contextual Bandits) to intelligently select songs that appeal to both users, creating a seamless blended playlist experience.

## Features

- RL-based song recommendation algorithm
- Blends two users' music preferences
- Considers audio features, genre distribution, and diversity
- Real-time playlist generation via Spotify API

## Project Structure

```
spotify feat/
├── src/
│   ├── data/              # Data collection and preprocessing
│   ├── models/            # RL agent and models
│   ├── training/          # Training scripts
│   ├── evaluation/        # Evaluation metrics and tools
│   └── api/               # API integration
├── config/                # Configuration files
├── data/                  # Processed data storage
├── notebooks/             # Jupyter notebooks for exploration
└── tests/                 # Unit tests
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up Spotify API credentials:
   - Get your Client ID and Client Secret from [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
   - Create a `.env` file in the root directory:
   ```
   SPOTIFY_CLIENT_ID=your_client_id
   SPOTIFY_CLIENT_SECRET=your_client_secret
   ```

3. Run the data collection script:
```bash
python src/data/collect_data.py
```

## Usage

### Phase 1: Data Collection

Collect user listening data:
```bash
python src/data/collect_data.py
```

### Phase 2: Test RL Environment

Test the Blend environment:
```bash
python src/models/test_env.py
```

This will:
- Load user data
- Create the RL environment
- Test with random actions to verify everything works

### Phase 3: Training

Train the RL agent:
```bash
python -m src.training.train
```

This will:
- Load user data and create the environment
- Train a DQN agent to learn optimal song selection
- Save the trained model to `models/blend_dqn.zip`
- Log training progress to `logs/training/`

**Note:** Your tracks need audio features. If tracks are missing features:
1. Re-authenticate with Spotify
2. Re-run data collection: `python -m src.data.collect_data`

### Phase 4: Evaluation

Evaluate trained agent:
```bash
python -m src.evaluation.evaluate
```

### Phase 5: Generate Playlist

Generate a blend playlist:
```bash
python -m src.training.generate_playlist
```

## Tech Stack

- Python 3.8+
- Stable-Baselines3 (RL algorithms)
- Gymnasium (RL environment)
- Spotipy (Spotify API)
- PyTorch/TensorFlow (Deep learning)
- Pandas, NumPy (Data processing)

