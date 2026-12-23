import gymnasium as gym

# Create the CartPole environment
env = gym.make("CartPole-v1")

# Reset the environment to its starting state
observation, info = env.reset()

print("Starting observation:", observation)
print("Environment:", env)

# Close the environment
env.close()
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

import gymnasium as gym

# Create the CartPole environment
env = gym.make("CartPole-v1")

# Number of episodes to run
num_episodes = 10

# Run the reinforcement learning episodes
for episode in range(num_episodes):

    # Reset environment at the beginning of each episode
    observation, info = env.reset()

    total_reward = 0
    steps = 0
    episode_over = False

    # Continue until the pole falls or 500 steps are reached
    while not episode_over:

        # Choose a random action: 0 = left, 1 = right
        action = env.action_space.sample()

        # Perform the action and observe the result
        new_observation, reward, terminated, truncated, info = env.step(action)

        # Update the current state
        observation = new_observation

        # Add the reward and count the step
        total_reward += reward
        steps += 1

        # Check whether the episode has ended
        episode_over = terminated or truncated

    # Display the results for this episode
    print("Episode:", episode + 1)
    print("Total Reward:", total_reward)
    print("Number of Steps:", steps)
    print("------------------------")

# Close the environment
env.close()

import gymnasium as gym

# Create CartPole environment
env = gym.make("CartPole-v1")

# Run at least 10 episodes
num_episodes = 10

# Store results
results = []

for episode in range(num_episodes):

    # Reset environment
    observation, info = env.reset()

    total_reward = 0
    steps = 0
    episode_over = False

    # Run until the episode ends
    while not episode_over:

        # Randomly choose an action
        # 0 = Left, 1 = Right
        action = env.action_space.sample()

        # Perform action
        new_observation, reward, terminated, truncated, info = env.step(action)

        # Update reward and step count
        total_reward += reward
        steps += 1

        # Check if episode has ended
        episode_over = terminated or truncated

        observation = new_observation

    # Save results
    results.append((episode + 1, total_reward, steps))

# Display results
print("\nCARTPOLE RESULTS")
print("-------------------------------")
print("Episode | Total Reward | Steps")

for episode, reward, steps in results:
    print(f"{episode:7} | {reward:12.1f} | {steps:5}")

# Calculate average reward
average_reward = sum(r[1] for r in results) / num_episodes

print("-------------------------------")
print("Average Reward:", round(average_reward, 2))

# Close environment
env.close()

import gymnasium as gym
import matplotlib.pyplot as plt

# Number of episodes for each approach
NUM_EPISODES = 50
SEED = 42


# Policy 1: Random actions
def random_policy(observation, env):
    return env.action_space.sample()


# Policy 2: Rule-based actions
def rule_based_policy(observation, env):
    pole_angle = observation[2]

    # If pole leans left, move left
    if pole_angle < 0:
        return 0

    # If pole leans right, move right
    return 1


# Function to run and record episodes
def run_policy(policy, policy_name, action_seed=None):

    env = gym.make("CartPole-v1")

    if action_seed is not None:
        env.action_space.seed(action_seed)

    rewards = []
    steps_list = []

    print(f"\nRunning {policy_name} policy...")

    for episode in range(NUM_EPISODES):

        # Reset environment
        observation, info = env.reset(seed=SEED + episode)

        total_reward = 0
        steps = 0
        terminated = False
        truncated = False

        # Run until episode ends
        while not (terminated or truncated):

            # Select action
            action = policy(observation, env)

            # Take action and observe result
            observation, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        steps_list.append(steps)

        print(
            f"Episode {episode + 1}: "
            f"Reward = {total_reward}, Steps = {steps}"
        )

    env.close()

    return rewards, steps_list


# Run both approaches
random_rewards, random_steps = run_policy(
    random_policy,
    "Random",
    action_seed=SEED
)

rule_rewards, rule_steps = run_policy(
    rule_based_policy,
    "Rule-based"
)


# Calculate average results
print("\n========== FINAL COMPARISON ==========")

print("Random Policy:")
print("Average reward:", round(sum(random_rewards) / NUM_EPISODES, 2))
print("Average steps:", round(sum(random_steps) / NUM_EPISODES, 2))

print("\nRule-Based Policy:")
print("Average reward:", round(sum(rule_rewards) / NUM_EPISODES, 2))
print("Average steps:", round(sum(rule_steps) / NUM_EPISODES, 2))


# Create performance graph
episodes = range(1, NUM_EPISODES + 1)

plt.figure(figsize=(10, 5))

plt.plot(
    episodes,
    random_rewards,
    label="Random Policy"
)

plt.plot(
    episodes,
    rule_rewards,
    label="Rule-Based Policy"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("CartPole: Random vs Rule-Based Policy")
plt.legend()
plt.grid(True)

plt.tight_layout()

# Save graph
plt.savefig("cartpole_policy_comparison.png")

# Display graph
plt.show()
# Create performance graph
episodes = range(1, NUM_EPISODES + 1)

plt.figure(figsize=(10, 5))

plt.plot(episodes, random_rewards, label="Random Policy")
plt.plot(episodes, rule_rewards, label="Rule-Based Policy")

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("CartPole: Random vs Rule-Based Policy")

plt.legend()
plt.grid(True)
plt.tight_layout()

# Save graph
plt.savefig("cartpole_policy_comparison.png", format="png")

# Display graph
plt.show()
Create separate CartPole project
