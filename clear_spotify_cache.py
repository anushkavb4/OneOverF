"""
Script to clear Spotify authentication cache.
Use this if you're getting 403 errors or authentication issues.
"""
from pathlib import Path
import os

def clear_cache():
    """Clear the Spotify authentication cache file."""
    cache_path = Path(".cache")
    
    if cache_path.exists():
        try:
            os.remove(cache_path)
            print("=" * 60)
            print("Spotify Cache Cleared Successfully")
            print("=" * 60)
            print(f"Removed: {cache_path.absolute()}")
            print()
            print("Next time you run collect_data.py, you'll be prompted")
            print("to authenticate again in your browser.")
            print()
        except Exception as e:
            print(f"Error removing cache file: {e}")
    else:
        print("=" * 60)
        print("No Cache File Found")
        print("=" * 60)
        print("The .cache file doesn't exist.")
        print("This means authentication hasn't been cached yet.")
        print()

if __name__ == "__main__":
    clear_cache()







