# Setup Instructions for Windows

## Step 1: Create a Virtual Environment

Open PowerShell in the project directory and run:
```powershell
python -m venv venv
```

This creates a `venv` folder in your project directory.

## Step 2: Activate the Virtual Environment

In PowerShell, run:
```powershell
.\venv\Scripts\Activate.ps1
```

**Note:** If you get an execution policy error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Your prompt should now show `(venv)` at the beginning.

## Step 3: Install Requirements

With the virtual environment activated, run:
```powershell
pip install -r requirements.txt
```

## Step 4: Create Test Data (Optional - for testing without Spotify API)

If you don't have Spotify API credentials or want to test without API access, create mock test data:
```powershell
$env:PYTHONPATH = "."
.\venv\Scripts\python.exe create_test_data.py
```

This will create mock user data at `data/raw/user_1_data.pkl` for testing purposes.

## Step 5: Run test_env

After installation completes, run:
```powershell
$env:PYTHONPATH = "."
.\venv\Scripts\python.exe src/models/test_env.py
```

**Note:** The test script expects user data at `data/raw/user_1_data.pkl`. You can:
- Create mock data using `create_test_data.py` (no API needed)
- Or collect real data using `.\venv\Scripts\python.exe src/data/collect_data.py` (requires Spotify API credentials in `.env` file)

## Summary

✅ **Virtual environment created** - `venv` folder in project directory
✅ **Requirements installed** - All packages from `requirements.txt` installed successfully  
✅ **Test data created** - Mock test data generated using `create_test_data.py`
✅ **Test script executed** - `test_env.py` ran successfully and generated a 10-song test playlist

## Troubleshooting

### General Issues
- If Python is not found, make sure Python 3.8+ is installed and added to PATH
- If pip is not found, try `python -m pip install -r requirements.txt`
- If you get module import errors, make sure to set `PYTHONPATH` as shown in Step 5

### Spotify Authentication Issues (403/401 Errors)
If you get a 403 or 401 error when collecting data, your authentication token has expired:

1. **Clear the authentication cache:**
   ```powershell
   $env:PYTHONPATH = "."
   .\venv\Scripts\python.exe clear_spotify_cache.py
   ```

2. **Run data collection again:**
   ```powershell
   $env:PYTHONPATH = "."
   .\venv\Scripts\python.exe src/data/collect_data.py
   ```
   A browser window will open for you to authenticate again.

### Test Data Issues
- If test_env.py fails due to missing data, create mock test data:
  ```powershell
  $env:PYTHONPATH = "."
  .\venv\Scripts\python.exe create_test_data.py
  ```

