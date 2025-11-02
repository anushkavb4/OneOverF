"""
Script to build candidate song pool from user data.
This expands the song selection pool with similar tracks from Spotify.
"""
from src.data.data_collector import DataCollector
from pathlib import Path
import pickle
import sys

def main():
    """Build candidate pool from user data."""
    print("=" * 60)
    print("Building Candidate Song Pool")
    print("=" * 60)
    print()
    
    data_dir = Path("data/raw")
    user_1_path = data_dir / "user_1_data.pkl"
    user_2_path = data_dir / "user_2_data.pkl"
    
    # Check if user 1 data exists
    if not user_1_path.exists():
        print("Error: User 1 data not found!")
        print("Please run data collection first:")
        print("  python src/data/collect_data.py")
        sys.exit(1)
    
    # Load user data
    print("Loading user data...")
    collector = DataCollector()
    user_1_data = collector.load_user_data("user_1_data.pkl")
    
    # Load or create user 2 data
    if user_2_path.exists():
        print("Loading User 2 data...")
        user_2_data = collector.load_user_data("user_2_data.pkl")
    else:
        print("User 2 data not found. Using User 1 data for both users.")
        user_2_data = user_1_data.copy()
    
    print(f"User 1: {user_1_data['num_tracks']} tracks, {len(user_1_data['genres'])} genres")
    print(f"User 2: {user_2_data['num_tracks']} tracks, {len(user_2_data['genres'])} genres")
    print()
    
    # Build candidate pool
    print("Building candidate pool...")
    print("This may take a few minutes as we fetch similar tracks from Spotify...")
    print()
    
    try:
        candidate_pool = collector.build_candidate_pool(
            user_1_data,
            user_2_data,
            max_songs=5000
        )
        
        # Save candidate pool
        pool_path = data_dir / "candidate_pool.pkl"
        with open(pool_path, 'wb') as f:
            pickle.dump(candidate_pool, f)
        
        print()
        print("=" * 60)
        print("Candidate Pool Built Successfully!")
        print("=" * 60)
        print(f"Candidate pool size: {len(candidate_pool)} songs")
        print(f"Saved to: {pool_path}")
        print()
        print("Next steps:")
        print("1. Train the RL model using: python train_model.py")
        print("2. Or test with existing environment: python src/models/test_env.py")
        print()
        
    except Exception as e:
        print(f"Error building candidate pool: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

