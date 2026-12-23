import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# =========================================
# STEP 1: CREATE THE FROZEN LAKE ENVIRONMENT
# =========================================

env = gym.make("FrozenLake-v1")

print("\nFROZEN LAKE ENVIRONMENT")
print("=" * 45)

print("Observation Space:", env.observation_space)
print("Action Space:", env.action_space)

# Get the number of states and actions
num_states = env.observation_space.n
num_actions = env.action_space.n

print("Number of States:", num_states)
print("Number of Actions:", num_actions)

# FrozenLake action meanings
action_names = ["LEFT", "DOWN", "RIGHT", "UP"]

print("\nAvailable Actions:")
for i, action in enumerate(action_names):
    print(i, ":", action)


# =========================================
# STEP 2: CREATE THE Q-TABLE
# =========================================

# Create a Q-table with 16 rows and 4 columns
# All values start at zero because the agent
# has no previous knowledge.

q_table = np.zeros((num_states, num_actions))

print("\nINITIAL Q-TABLE")
print(q_table)

print("\nQ-Table Shape:", q_table.shape)


# =========================================
# STEP 3: SET LEARNING PARAMETERS
# =========================================

episodes = 10000
max_steps = 100

learning_rate = 0.1
discount_factor = 0.99

episode_rewards = []


# =========================================
# STEP 4: TRAIN THE AGENT
# =========================================

for episode in range(episodes):

    # Reset the environment at the beginning
    state, info = env.reset()

    state = int(state)

    total_reward = 0

    # Continue until the episode ends
    for step in range(max_steps):

        # Choose a random action
        action = env.action_space.sample()

        # Take the action and observe the result
        next_state, reward, terminated, truncated, info = env.step(action)

        next_state = int(next_state)

        # Check whether the episode has ended
        done = terminated or truncated

        # Calculate the future reward
        if terminated:
            target = reward
        else:
            target = reward + discount_factor * np.max(q_table[next_state])

        # Update the Q-table
        old_value = q_table[state, action]

        q_table[state, action] = (
            old_value
            + learning_rate * (target - old_value)
        )

        # Update the current state
        state = next_state

        total_reward += reward

        # Stop if the episode has finished
        if done:
            break

    episode_rewards.append(total_reward)


# =========================================
# STEP 5: DISPLAY THE LEARNED Q-TABLE
# =========================================

print("\nTRAINING COMPLETED!")
print("=" * 45)

print("\nFINAL Q-TABLE:")
print(np.round(q_table, 3))

print("\nNumber of Episodes:", episodes)

print("Final Q-Table Shape:", q_table.shape)


# =========================================
# STEP 6: DISPLAY THE LEARNING GRAPH
# =========================================

plt.figure(figsize=(10, 6))

plt.plot(
    episode_rewards,
    alpha=0.4,
    label="Reward per Episode"
)

# Calculate average reward over 500 episodes
window = 500

average_rewards = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.plot(
    np.arange(window - 1, episodes),
    average_rewards,
    color="red",
    linewidth=2,
    label="500-Episode Average"
)

plt.title("FrozenLake Agent Training Progress")
plt.xlabel("Episodes")
plt.ylabel("Total Reward")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save the graph
plt.savefig(
    "frozenlake_training.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nTraining graph saved successfully!")

plt.show()


# =========================================
# STEP 7: CLOSE THE ENVIRONMENT
# =========================================

env.close()

print("\nFROZEN LAKE PROJECT COMPLETED!")
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# =========================================
# STEP 1: CREATE FROZENLAKE ENVIRONMENT
# =========================================

env = gym.make("FrozenLake-v1")

num_states = env.observation_space.n
num_actions = env.action_space.n

lake_map = env.unwrapped.desc.copy()

print("\nFROZENLAKE ENVIRONMENT")
print("=" * 45)

print("Observation Space:", env.observation_space)
print("Action Space:", env.action_space)

print("Number of States:", num_states)
print("Number of Actions:", num_actions)


# =========================================
# STEP 2: CREATE THE Q-TABLE
# =========================================

# 16 states and 4 possible actions
# All values start at zero

q_table = np.zeros((num_states, num_actions))

print("\nINITIAL Q-TABLE")
print(q_table)

print("\nQ-Table Shape:", q_table.shape)


# =========================================
# STEP 3: SET LEARNING PARAMETERS
# =========================================

episodes = 50000
max_steps = 100

learning_rate = 0.1
discount_factor = 0.99

epsilon = 1.0
epsilon_min = 0.05

# Random generator for reproducibility
rng = np.random.default_rng(42)

episode_rewards = []

print("\nTRAINING STARTED...")


# =========================================
# STEP 4: TRAIN THE AGENT
# =========================================

for episode in range(episodes):

    # Reset environment
    if episode == 0:
        state, info = env.reset(seed=42)
    else:
        state, info = env.reset()

    total_reward = 0

    for step in range(max_steps):

        # Epsilon-greedy action selection
        # Explore by choosing a random action
        if rng.random() < epsilon:

            action = int(rng.integers(num_actions))

        # Exploit by choosing the best learned action
        else:

            action = int(np.argmax(q_table[state]))

        # Perform the selected action
        next_state, reward, terminated, truncated, info = env.step(action)

        # Bellman equation / Q-learning update
        old_value = q_table[state, action]

        if terminated:

            target = reward

        else:

            target = (
                reward
                + discount_factor * np.max(q_table[next_state])
            )

        # Update Q-table
        q_table[state, action] = (
            old_value
            + learning_rate * (target - old_value)
        )

        # Move to the next state
        state = next_state

        total_reward += reward

        # End episode if terminated or truncated
        if terminated or truncated:
            break

    episode_rewards.append(total_reward)

    # Gradually reduce exploration
    progress = min(episode / (episodes * 0.8), 1.0)

    epsilon = max(
        epsilon_min,
        1.0 - progress * (1.0 - epsilon_min)
    )

    # Display training progress
    if (episode + 1) % 5000 == 0:

        recent_success = np.mean(
            episode_rewards[-1000:]
        ) * 100

        print(
            f"Episode {episode + 1}/{episodes} | "
            f"Recent Success: {recent_success:.2f}% | "
            f"Epsilon: {epsilon:.3f}"
        )


print("\nTRAINING COMPLETED!")


# =========================================
# STEP 5: DISPLAY FINAL Q-TABLE
# =========================================

print("\nFINAL LEARNED Q-TABLE")
print("=" * 55)

print(np.round(q_table, 3))

print("\nQ-Table Shape:", q_table.shape)


# Save Q-table
output_folder = Path(__file__).resolve().parent

np.save(
    output_folder / "frozenlake_qtable.npy",
    q_table
)

np.savetxt(
    output_folder / "frozenlake_qtable.csv",
    q_table,
    delimiter=",",
    fmt="%.6f"
)

print("\nQ-table saved successfully!")


# =========================================
# STEP 6: CONVERT ACTIONS INTO ARROWS
# =========================================

action_arrows = ["←", "↓", "→", "↑"]


def interpret_q_table(q_table, lake_map):

    policy_grid = []

    for row in range(4):

        policy_row = []

        for col in range(4):

            state = row * 4 + col

            tile = lake_map[row, col].decode("utf-8")

            if tile == "H":

                symbol = "H"

            elif tile == "G":

                symbol = "G"

            else:

                best_action = np.argmax(q_table[state])

                arrow = action_arrows[best_action]

                if tile == "S":

                    symbol = "S" + arrow

                else:

                    symbol = arrow

            policy_row.append(symbol)

        policy_grid.append(policy_row)

    return policy_grid


policy = interpret_q_table(q_table, lake_map)


print("\nLEARNED FROZENLAKE POLICY")
print("=" * 45)

for row in policy:

    print(" | ".join(f"{cell:^3}" for cell in row))


# Save policy to text file
policy_text = "\n".join(
    " | ".join(f"{cell:^3}" for cell in row)
    for row in policy
)

with open(
    output_folder / "frozenlake_policy.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(policy_text)


# =========================================
# STEP 7: TEST THE TRAINED AGENT
# =========================================

test_env = gym.make("FrozenLake-v1")

test_episodes = 100

successful_episodes = 0

print("\nTESTING THE TRAINED AGENT")
print("=" * 45)

for episode in range(test_episodes):

    if episode == 0:

        state, info = test_env.reset(seed=12345)

    else:

        state, info = test_env.reset()

    for step in range(max_steps):

        # Use the learned policy without exploration
        action = int(np.argmax(q_table[state]))

        next_state, reward, terminated, truncated, info = (
            test_env.step(action)
        )

        state = next_state

        if terminated or truncated:

            if reward > 0:

                successful_episodes += 1

            break


# Calculate success rate
success_rate = (
    successful_episodes / test_episodes
) * 100

print("\nTEST RESULTS")
print("=" * 45)

print("Total Test Episodes:", test_episodes)

print("Successful Episodes:", successful_episodes)

print("Failed Episodes:", test_episodes - successful_episodes)

print("Success Rate:", round(success_rate, 2), "%")

if success_rate >= 70:

    print("Excellent! The agent learned a good policy.")

elif success_rate < 30:

    print("The agent needs more training or tuning.")

else:

    print("The agent learned a policy, but it can be improved.")


# Close test environment
test_env.close()
env.close()


# =========================================
# STEP 8: VISUALIZE LEARNING PROGRESS
# =========================================

plt.figure(figsize=(10, 6))

plt.plot(
    episode_rewards,
    alpha=0.25,
    label="Reward per Episode"
)

# Calculate moving average
window = 1000

average_rewards = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.plot(
    np.arange(window - 1, episodes),
    average_rewards,
    color="red",
    linewidth=2,
    label="1000-Episode Average"
)

plt.title("FrozenLake Learning Progress")
plt.xlabel("Training Episodes")
plt.ylabel("Reward")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "frozenlake_learning_curve.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nLearning curve saved successfully!")

plt.show()


# =========================================
# STEP 9: FINAL OUTPUT
# =========================================

print("\n" + "=" * 55)
print("FROZENLAKE REINFORCEMENT LEARNING COMPLETED!")
print("=" * 55)

print("Q-table, policy, and learning graph saved.")

print("Final Success Rate:", round(success_rate, 2), "%")
