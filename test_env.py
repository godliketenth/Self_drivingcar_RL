# test_env.py

from environment.wrappers import make_env

def test_environment():
    print("🔧 Creating environment...")
    env = make_env()

    print("📐 Observation space:", env.observation_space)
    print("🕹️  Action space     :", env.action_space)

    print("\n🔄 Running 3 test episodes...\n")

    for episode in range(3):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        while True:
            # Take a random action (agent hasn't learned yet)
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            episode_reward += reward
            steps += 1

            if terminated or truncated:
                break

        print(f"  Episode {episode + 1} → Steps: {steps:4d} | "
              f"Reward: {episode_reward:7.2f} | "
              f"Crashed: {info.get('crash', False)} | "
              f"Success: {info.get('arrive_dest', False)}")

    env.close()
    print("\n✅ Environment working correctly!")

if __name__ == "__main__":
    test_environment()