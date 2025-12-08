"""
Setup script to help initialize the project environment.
"""
import os
from pathlib import Path


def create_directories():
    """Create necessary project directories."""
    directories = [
        "data/raw",
        "data/processed",
        "models",
        "logs",
        "config",
        "src/data",
        "src/api",
        "src/models",
        "src/training",
        "src/evaluation",
        "notebooks",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Create __init__.py files for Python packages
    init_files = [
        "src/__init__.py",
        "src/models/__init__.py",
        "src/training/__init__.py",
        "src/evaluation/__init__.py"
    ]
    
    for init_file in init_files:
        Path(init_file).touch()
        print(f"Created: {init_file}")


def create_env_template():
    """Create .env.template file."""
    env_template = """# Spotify API Credentials
# Get these from https://developer.spotify.com/dashboard
SPOTIFY_CLIENT_ID=your_client_id_here
SPOTIFY_CLIENT_SECRET=your_client_secret_here
"""
    
    env_file = Path(".env.template")
    if not env_file.exists():
        env_file.write_text(env_template)
        print("Created .env.template file")
        print("\nNext steps:")
        print("1. Copy .env.template to .env")
        print("2. Fill in your Spotify API credentials")
        print("3. Get credentials from: https://developer.spotify.com/dashboard")
    else:
        print(".env.template already exists")


def main():
    """Run setup."""
    print("=" * 60)
    print("Setting up Spotify Blend project...")
    print("=" * 60)
    print()
    
    create_directories()
    print()
    create_env_template()
    
    print()
    print("=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Copy .env.template to .env and add your Spotify credentials")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Run data collection: python src/data/collect_data.py")


if __name__ == "__main__":
    main()







