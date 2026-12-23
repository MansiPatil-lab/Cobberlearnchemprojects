import gymnasium as gym

# Create the CartPole environment
env = gym.make("CartPole-v1")

# Reset the environment
observation, info = env.reset()

# Display information
print("Starting observation:", observation)
print("Environment:", env)

# Display available states and actions
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

# Close the environment
env.close()