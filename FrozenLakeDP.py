import numpy as np
import gymnasium as gym
import time

env = gym.make("FrozenLake-v1", render_mode='human',is_slippery=True) #
num_states = env.observation_space.n
num_actions = env.action_space.n

V = np.zeros(num_states)  # state-value function
gamma = 0.99  # discount factor
theta = 1e-8  # threshold for stopping criteria

for iteration in range(1000):
    delta = 0
    for s in range(num_states):
        v = V[s]
        Q_s = np.zeros(num_actions)
        for a in range(num_actions):
            for prob, next_state, reward, done in env.unwrapped.P[s][a]: #Uses the environment’s transition table env.env.P for all possible actions.
                Q_s[a] += prob * (reward + gamma * V[next_state] * (not done))
        V[s] = np.max(Q_s)
        delta = max(delta, abs(v - V[s]))
    if delta < theta:
        break
# Derive policy from the optimal value function
policy = np.zeros(num_states, dtype=int)
for s in range(num_states):
    Q_s = np.zeros(num_actions)
    for a in range(num_actions):
        for prob, next_state, reward, done in env.unwrapped.P[s][a]:
            Q_s[a] += prob * (reward + gamma * V[next_state] * (not done))
    policy[s] = np.argmax(Q_s)
print("Optimal Value Function:" , V)
# for episode in range(5):
#     state, _ = env.reset()
#     done = False
#     while not done:
#         action = policy[state]
#         state, reward, terminated, truncated, _ = env.step(action)
#         done = terminated or truncated
#         time.sleep(0.5)
#     print(f"Episode {episode+1} finished. Reward: {reward}")
# env.close()
