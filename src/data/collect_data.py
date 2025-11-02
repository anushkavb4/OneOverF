"""
Main script for collecting user data from Spotify.
Run this to gather data for training the RL model.
"""
from src.data.data_collector import DataCollector
import sys


def main():
    """Main data collection script."""
    collector = DataCollector()
    
    print("=" * 60)
    print("Spotify Blend - Data Collection")
    print("=" * 60)
    print("\nThis script will collect your Spotify listening data.")
    print("You'll need to authenticate via your browser.\n")
    
    try:
        # Collect data for current authenticated user
        # For two users, you'll need to handle authentication for both
        # For now, we'll collect for the current user as User 1
        
        user_1_data = collector.collect_user_data()
        collector.save_user_data(user_1_data, "user_1_data.pkl")
        
        print("\n" + "=" * 60)
        print("Data collection complete!")
        print("=" * 60)
        print(f"\nCollected {user_1_data['num_tracks']} unique tracks")
        print(f"Genres identified: {len(user_1_data['genres'])}")
        print("\nNext steps:")
        print("1. Collect data for User 2 (or use the same data)")
        print("2. Build candidate pool using build_candidate_pool()")
        print("3. Start training the RL model")
        
    except Exception as e:
        print(f"Error during data collection: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

