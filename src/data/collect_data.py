"""
Main script for collecting user data from Spotify.
Run this to gather data for training the RL model.
This script collects data for TWO users to create a blend.
"""
from src.data.data_collector import DataCollector
from pathlib import Path
import sys
import os


def main():
    """Main data collection script."""
    print("=" * 60)
    print("Spotify Blend - Data Collection")
    print("=" * 60)
    print("\nThis script will collect Spotify listening data for TWO users.")
    print("You'll need to authenticate for BOTH users via your browser.\n")
    
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if user 1 data already exists
    user_1_path = data_dir / "user_1_data.pkl"
    user_2_path = data_dir / "user_2_data.pkl"
    
    collector = DataCollector()
    
    try:
        # Collect data for User 1
        print("\n" + "=" * 60)
        print("COLLECTING DATA FOR USER 1")
        print("=" * 60)
        print("\nPlease authenticate as User 1 in your browser...")
        print()
        
        if user_1_path.exists():
            response = input(f"User 1 data already exists at {user_1_path}.\n"
                           f"Skip User 1 collection? (y/n): ").strip().lower()
            if response == 'y':
                print("Loading existing User 1 data...")
                user_1_data = collector.load_user_data("user_1_data.pkl")
            else:
                user_1_data = collector.collect_user_data()
                collector.save_user_data(user_1_data, "user_1_data.pkl")
        else:
            user_1_data = collector.collect_user_data()
            collector.save_user_data(user_1_data, "user_1_data.pkl")
        
        user_1_id = user_1_data['user_id']
        print(f"\n✓ User 1 data collected: {user_1_data['num_tracks']} tracks")
        print(f"  User ID: {user_1_id}")
        
        # Collect data for User 2
        print("\n" + "=" * 60)
        print("COLLECTING DATA FOR USER 2")
        print("=" * 60)
        print("\n⚠ IMPORTANT: You need to authenticate as a DIFFERENT user!")
        print("   If you're using the same Spotify account, the blend won't work properly.")
        print("\nPlease authenticate as User 2 in your browser...")
        print()
        
        # Clear cache to allow authentication as different user
        cache_path = ".cache"
        if os.path.exists(cache_path):
            print("Clearing authentication cache to allow User 2 login...")
            try:
                os.remove(cache_path)
            except Exception as e:
                print(f"Warning: Could not clear cache: {e}")
                print("You may need to manually clear .cache file")
        
        if user_2_path.exists():
            response = input(f"User 2 data already exists at {user_2_path}.\n"
                           f"Skip User 2 collection? (y/n): ").strip().lower()
            if response == 'y':
                print("Loading existing User 2 data...")
                # Recreate collector with new auth
                collector = DataCollector()
                user_2_data = collector.load_user_data("user_2_data.pkl")
            else:
                # Recreate collector to get new auth
                collector = DataCollector()
                user_2_data = collector.collect_user_data()
                collector.save_user_data(user_2_data, "user_2_data.pkl")
        else:
            # Recreate collector to get new auth for User 2
            collector = DataCollector()
            user_2_data = collector.collect_user_data()
            collector.save_user_data(user_2_data, "user_2_data.pkl")
        
        user_2_id = user_2_data['user_id']
        print(f"\n✓ User 2 data collected: {user_2_data['num_tracks']} tracks")
        print(f"  User ID: {user_2_id}")
        
        # Validate that both users are different
        if user_1_id == user_2_id:
            print("\n" + "=" * 60)
            print("⚠ WARNING: Both users have the same User ID!")
            print("=" * 60)
            print("The blend system requires TWO DIFFERENT users to work properly.")
            print("You've collected data for the same user twice.")
            print("\nThis will still work, but it's essentially blending one user with themselves.")
            print("For a proper blend, please:")
            print("1. Delete user_2_data.pkl")
            print("2. Run this script again")
            print("3. Authenticate as a DIFFERENT Spotify account for User 2")
            print()
            response = input("Continue anyway? (y/n): ").strip().lower()
            if response != 'y':
                print("Exiting. Please collect data for a different user.")
                sys.exit(1)
        else:
            print("\n✓ Validation: Both users are different!")
        
        # Summary
        print("\n" + "=" * 60)
        print("DATA COLLECTION COMPLETE!")
        print("=" * 60)
        print(f"\nUser 1: {user_1_data['num_tracks']} tracks, {len(user_1_data['genres'])} genres")
        print(f"User 2: {user_2_data['num_tracks']} tracks, {len(user_2_data['genres'])} genres")
        print("\nNext steps:")
        print("1. Build candidate pool: python build_candidate_pool.py")
        print("2. Train the model: python train_model.py")
        print("3. Generate blend: python src/training/generate_playlist.py")
        
    except KeyboardInterrupt:
        print("\n\nCollection interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during data collection: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


