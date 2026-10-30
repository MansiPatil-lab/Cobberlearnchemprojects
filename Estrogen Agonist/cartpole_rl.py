
import gymnasium as gym
import matplotlib.pyplot as plt
import csv

# Number of episodes
num_episodes = 20

# Function to test a policy
def run_policy(policy_name):
    env = gym.make("CartPole-v1")
    env.action_space.seed(42)
    results = []

    for episode in range(num_episodes):
        state, info = env.reset(seed=100 + episode)
        total_reward = 0
        steps = 0

        while True:
            if policy_name == "Random":
                action = env.action_space.sample()
            else:
                # Negative angle = leaning left
                # Positive angle = leaning right
                angle = state[2]
                action = 0 if angle < 0 else 1

            # Perform the action
            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        results.append((episode + 1, total_reward, steps))
        print(f"{policy_name} - Episode {episode + 1}: "
              f"Reward = {total_reward:.0f}, Steps = {steps}")

    env.close()
    return results


# Test both approaches
random_results = run_policy("Random")
rule_results = run_policy("Rule-Based")

# Calculate averages
for name, results in [
    ("Random", random_results),
    ("Rule-Based", rule_results)
]:
    avg_reward = sum(r[1] for r in results) / num_episodes
    avg_steps = sum(r[2] for r in results) / num_episodes

    print(f"\n{name} Results")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Steps: {avg_steps:.2f}")

# Save results to CSV
with open("cartpole_comparison.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Policy", "Episode", "Reward", "Steps"])

    for name, results in [
        ("Random", random_results),
        ("Rule-Based", rule_results)
    ]:
        for episode, reward, steps in results:
            writer.writerow([name, episode, reward, steps])

# Create comparison graph
episodes = range(1, num_episodes + 1)

plt.figure(figsize=(10, 5))

plt.plot(
    episodes,
    [r[1] for r in random_results],
    marker="o",
    label="Random"
)

plt.plot(
    episodes,
    [r[1] for r in rule_results],
    marker="s",
    label="Rule-Based"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("CartPole: Random vs Rule-Based Policy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("cartpole_comparison.png")
plt.show()

print("\nComparison completed!")
