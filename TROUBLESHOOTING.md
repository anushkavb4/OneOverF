# Troubleshooting Guide

## Issue: 403 Forbidden on Audio Features API

### Problem
When collecting data, you get 0 tracks because the audio-features API returns 403 (Forbidden) errors.

### Root Cause
The Spotify API is rejecting audio-features requests even though audio features should be publicly accessible.

### Solutions to Try

#### 1. Check Spotify Developer Dashboard Settings

Go to https://developer.spotify.com/dashboard:

1. **Verify App Status:**
   - Is your app in "Development" mode?
   - If yes, make sure you've added yourself as a user (up to 25 users allowed)

2. **Verify Redirect URI:**
   - Go to your app settings
   - Under "Redirect URIs", ensure you have exactly: `http://127.0.0.1:8000/callback`
   - It must match EXACTLY (case-sensitive, no trailing slashes)

3. **Check App Settings:**
   - App name, description, etc. should be filled out
   - Save all changes

#### 2. Re-authenticate with Fresh Token

1. Delete the cache file:
   ```bash
   del .cache
   ```
   Or on Windows PowerShell:
   ```powershell
   Remove-Item .cache
   ```

2. Re-run the data collection:
   ```bash
   python -m src.data.collect_data
   ```
   This will open your browser for re-authentication.

#### 3. Verify API Permissions

Audio features API should work without special scopes, but try:

1. Make sure your `.env` file has correct credentials:
   ```
   SPOTIFY_CLIENT_ID=your_client_id
   SPOTIFY_CLIENT_SECRET=your_client_secret
   ```

2. Check that credentials match what's in Spotify Dashboard

#### 4. Test with Different Authentication

Try using client credentials flow for audio features (if needed):

Audio features are public, so they should work. If they don't, there might be an issue with your app configuration in Spotify Dashboard.

#### 5. Alternative: Use Tracks Without Audio Features (Temporary Workaround)

If you can't get audio features to work, you could:
1. Temporarily modify the code to work without audio features
2. Use genre-based or popularity-based features instead
3. Test the RL environment with simplified features

### Next Steps

1. First, try re-authenticating (delete `.cache` and re-run collection)
2. Check Spotify Developer Dashboard settings
3. If still failing, check if your Spotify account has any restrictions

### Checking Your Current Status

Run the debug script:
```bash
python debug_collection.py
```

This will show you exactly where the failure is occurring.







