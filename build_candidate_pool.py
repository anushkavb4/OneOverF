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
    
    # Load user 2 data
    if user_2_path.exists():
        print("Loading User 2 data...")
        user_2_data = collector.load_user_data("user_2_data.pkl")
    else:
        print("\n" + "=" * 60)
        print("ERROR: User 2 data not found!")
        print("=" * 60)
        print(f"Expected file: {user_2_path}")
        print("\nThe blend system requires TWO users to work properly.")
        print("Please collect data for User 2 first:")
        print("  python src/data/collect_data.py")
        print("\nIf you want to test with a single user, you should:")
        print("1. Collect data for User 2 (even if it's a different account)")
        print("2. Or create a copy: cp data/raw/user_1_data.pkl data/raw/user_2_data.pkl")
        print("   (Note: This will blend a user with themselves, which isn't ideal)")
        sys.exit(1)
    
    # Validate users are different
    user_1_id = user_1_data.get('user_id', 'unknown')
    user_2_id = user_2_data.get('user_id', 'unknown')
    
    print(f"User 1: {user_1_data['num_tracks']} tracks, {len(user_1_data['genres'])} genres (ID: {user_1_id})")
    print(f"User 2: {user_2_data['num_tracks']} tracks, {len(user_2_data['genres'])} genres (ID: {user_2_id})")
    
    if user_1_id == user_2_id:
        print("\n" + "=" * 60)
        print("⚠ WARNING: Both users have the same User ID!")
        print("=" * 60)
        print("You're building a candidate pool for the same user twice.")
        print("This will still work, but for a proper blend, use two different users.")
        print("=" * 60)
        print()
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


