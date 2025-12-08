"""
Test script for the Blend RL environment.
Run this to verify the environment works correctly.
"""
from src.models.env_utils import create_blend_environment, test_environment
from src.models.blend_env import BlendEnv
from pathlib import Path
import pickle


def main():
    """Test the Blend environment."""
    print("=" * 60)
    print("Blend Environment Test")
    print("=" * 60)
    print()
    
    # Check if user data exists
    user_1_path = Path("data/raw/user_1_data.pkl")
    
    if not user_1_path.exists():
        print("Error: User data not found!")
        print("Please run data collection first:")
        print("  python src/data/collect_data.py")
        print("Or create mock test data:")
        print("  python create_test_data.py")
        return
    
    try:
        # Load user data
        print("Loading user data...")
        with open(user_1_path, 'rb') as f:
            user_1_data = pickle.load(f)
        
        # Create candidate pool from user tracks (for testing without API)
        # In production, this would use DataCollector to get similar tracks
        candidate_pool = user_1_data['tracks'].copy()
        
        # If user 2 data exists, add those tracks too
        user_2_path = Path("data/raw/user_2_data.pkl")
        if user_2_path.exists():
            with open(user_2_path, 'rb') as f:
                user_2_data = pickle.load(f)
            # Combine tracks for candidate pool
            seen_ids = {t['id'] for t in candidate_pool}
            for track in user_2_data['tracks']:
                if track['id'] not in seen_ids:
                    candidate_pool.append(track)
                    seen_ids.add(track['id'])
        else:
            # Use user 1 data for both users (testing mode)
            print("\n⚠ WARNING: User 2 data not found. Using User 1 data for both users.")
            print("   This is for testing only. For proper blending, collect data for User 2.")
            print("   Run: python src/data/collect_data.py")
            print()
            user_2_data = user_1_data.copy()
        
        print(f"Candidate pool size: {len(candidate_pool)} songs")
        
        # Create environment directly to avoid API calls
        print("Creating environment...")
        env = BlendEnv(
            user_1_data=user_1_data,
            user_2_data=user_2_data,
            candidate_songs=candidate_pool,
            playlist_length=10  # Short playlist for testing
        )
        print("Environment created successfully!")
        print()
        
        # Test environment
        test_environment(env, num_steps=10)
        
    except Exception as e:
        print(f"Error testing environment: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

