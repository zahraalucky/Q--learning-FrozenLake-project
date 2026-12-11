# Q-Learning FrozenLake Project
# Install: python -m pip install gymnasium torch numpy matplotlib


import gymnasium as gym
import torch
import random
import numpy as np
import matplotlib.pyplot as plt

print(f"PyTorch Version: {torch.__version__}")
print(f"Gymnasium Version: {gym.__version__}")



env = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=True
)

state_size = env.observation_space.n
action_size = env.action_space.n

print("Environment: FrozenLake-v1")
print("Map Size: 4x4")
print("Number of States:", state_size)
print("Number of Actions:", action_size)
print("Slippery Mode:", True)





learning_rate = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_decay = 0.999
epsilon_min = 0.01

num_episodes = 10000

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

env.reset(seed=SEED)
env.action_space.seed(SEED)

print("Hyperparameters:")
print("Learning Rate:", learning_rate)
print("Gamma:", gamma)
print("Initial Epsilon:", epsilon)
print("Epsilon Decay:", epsilon_decay)
print("Minimum Epsilon:", epsilon_min)
print("Number of Episodes:", num_episodes)
print("Random Seed:", SEED)



q_table = torch.zeros(
    (state_size, action_size),
    dtype=torch.float32
)

print("Q-Table Shape:", q_table.shape)
print("\nInitial Q-Table:")
print(q_table)



rewards_all_episodes = []
epsilon_history = []
q_change_history = []

for episode in range(num_episodes):

    state, info = env.reset()

    done = False
    total_reward = 0

    q_table_before = q_table.clone()

    while not done:

        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = torch.argmax(q_table[state]).item()

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        current_q = q_table[state, action]

        if terminated:
            target_q = torch.tensor(
                reward,
                dtype=torch.float32
            )
        else:
            best_next_q = torch.max(q_table[next_state])

            target_q = (
                reward + gamma * best_next_q
            )

        td_error = target_q - current_q

        q_table[state, action] = (
            current_q + learning_rate * td_error
        )

        state = next_state

        total_reward += reward

    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    rewards_all_episodes.append(total_reward)

    epsilon_history.append(epsilon)

    q_change = torch.max(
        torch.abs(q_table - q_table_before)
    ).item()

    q_change_history.append(q_change)

    if (episode + 1) % 1000 == 0:

        avg_reward = np.mean(
            rewards_all_episodes[-1000:]
        )

        print(
            f"Episode: {episode + 1}/{num_episodes} | "
            f"Average Reward: {avg_reward:.3f} | "
            f"Epsilon: {epsilon:.3f} | "
            f"Q Change: {q_change:.6f}"
        )

print("\nTraining completed successfully!")



def plot_training_results(
    rewards,
    epsilon_values,
    window=100
):

    moving_avg = np.convolve(
        rewards,
        np.ones(window) / window,
        mode="valid"
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        rewards,
        alpha=0.25,
        label="Reward per Episode"
    )

    plt.plot(
        np.arange(window - 1, len(rewards)),
        moving_avg,
        linewidth=2,
        label=f"Moving Average ({window} Episodes)"
    )

    plt.title("Q-Learning Training Progress")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    # Plot 2: Success Rate
    plt.figure(figsize=(12, 5))

    plt.plot(
        np.arange(window - 1, len(rewards)),
        moving_avg * 100,
        linewidth=2,
        label="Success Rate"
    )

    plt.title("Success Rate During Training")
    plt.xlabel("Episode")
    plt.ylabel("Success Rate (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    plt.figure(figsize=(12, 5))

    plt.plot(
        epsilon_values,
        linewidth=2
    )

    plt.title("Epsilon Decay During Training")
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.grid(alpha=0.3)
    plt.show()


plot_training_results(
    rewards_all_episodes,
    epsilon_history,
    window=100
)



plt.figure(figsize=(12, 5))

plt.plot(
    q_change_history,
    alpha=0.3,
    label="Q-Table Change per Episode"
)

window = 100

q_change_avg = np.convolve(
    q_change_history,
    np.ones(window) / window,
    mode="valid"
)

plt.plot(
    np.arange(window - 1, len(q_change_history)),
    q_change_avg,
    linewidth=2,
    label="Moving Average of Q-Table Changes"
)

plt.title("Q-Table Changes During Training")
plt.xlabel("Episode")
plt.ylabel("Maximum Absolute Q-Value Change")
plt.legend()
plt.grid(alpha=0.3)
plt.show()



test_env = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=True
)

num_test_episodes = 1000
success_count = 0

test_env.reset(seed=SEED + 10000)

for episode in range(num_test_episodes):

    state, info = test_env.reset()

    done = False

    while not done:

        action = torch.argmax(q_table[state]).item()

        next_state, reward, terminated, truncated, info = (
            test_env.step(action)
        )

        done = terminated or truncated

        state = next_state

        if terminated and reward == 1.0:
            success_count += 1

success_rate = (
    success_count / num_test_episodes
) * 100

print("Evaluation Results")
print("----------------------------")

print("Total Test Episodes:", num_test_episodes)

print("Successful Episodes:", success_count)

print("Failed Episodes:", num_test_episodes - success_count)

print(f"Success Rate: {success_rate:.2f}%")

test_env.close()



print("Final Learned Q-Table")
print("======================")

print(q_table)

print("\nQ-Table Statistics")

print("Maximum Q-Value:",
      torch.max(q_table).item())

print("Minimum Q-Value:",
      torch.min(q_table).item())

print("Mean Q-Value:",
      torch.mean(q_table).item())



action_symbols = {
    0: "\u2190",
    1: "\u2193",
    2: "\u2192",
    3: "\u2191"
}


lake_map = env.unwrapped.desc

policy = []

for state in range(state_size):

    best_action = torch.argmax(q_table[state]).item()

    policy.append(action_symbols[best_action])

policy_grid = np.array(policy).reshape(4, 4)

plt.figure(figsize=(7, 7))

for i in range(4):

    for j in range(4):

        cell = lake_map[i][j].decode("utf-8")

        if cell == "H":
            label = "H"
        elif cell == "G":
            label = "G"
        elif cell == "S":
            label = "S"
        else:
            label = policy_grid[i, j]

        plt.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold"
        )

plt.xticks(range(4))
plt.yticks(range(4))

plt.xlim(-0.5, 3.5)
plt.ylim(3.5, -0.5)

plt.grid(True)
plt.title("Learned Q-Learning Policy")
plt.show()



env.close()

print("All environments closed successfully.")
