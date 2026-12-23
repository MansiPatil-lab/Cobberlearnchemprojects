import gymnasium as gym

# Create the CartPole environment
env = gym.make("CartPole-v1")

# Reset the environment to its starting state
observation, info = env.reset()

print("Starting observation:", observation)
print("Environment:", env)

# Close the environment
env.close()