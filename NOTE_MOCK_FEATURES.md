# Note: Mock Audio Features

## Current Status

Your Spotify app is experiencing 403 errors when accessing the audio-features API endpoint. As a **temporary workaround**, the code now generates **mock audio features** based on track metadata (popularity, duration) so you can:

1. ✅ Test the RL environment
2. ✅ Train the RL model  
3. ✅ Generate playlists
4. ✅ See the full pipeline working

## What Are Mock Features?

Mock features are simplified audio features generated from:
- **Popularity**: Used to estimate danceability, energy, valence
- **Duration**: Used as-is
- **Defaults**: Other features use reasonable defaults

## Limitations

⚠️ **Important**: Mock features are NOT as accurate as real audio features:
- Playlist quality will be lower
- Model training will be less effective
- Results are for testing/demonstration only

## Next Steps

1. **For Development/Testing**: Continue with mock features
2. **For Production**: Fix the API issue by:
   - Creating a new Spotify app
   - Contacting Spotify Developer Support
   - Checking app configuration in Dashboard

## How to Fix API Issue

Once you fix the API and get real audio features:
1. Re-run data collection: `python -m src.data.collect_data`
2. Real features will automatically replace mock features
3. Retrain your model with real data

## Identifying Mock Features

Tracks with mock features have `_mock_features: True` in their data. When you see messages like "Using mock features based on track metadata", that means the API failed but the code is working around it.







