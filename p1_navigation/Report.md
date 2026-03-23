# Project 1: Navigation — Report

## Learning Algorithm

This project uses a **Deep Q-Network (DQN)** to train an agent to navigate a large, square world and collect yellow bananas while avoiding blue bananas. The implementation follows the DQN algorithm introduced by [Mnih et al. (2015)](https://www.nature.com/articles/nature14236), incorporating two key techniques:

### Experience Replay

The agent stores experience tuples `(state, action, reward, next_state, done)` in a fixed-size replay buffer. During training, mini-batches are sampled uniformly at random from this buffer. This breaks the correlation between consecutive experiences and allows the agent to learn from each experience multiple times.

### Fixed Q-Targets

Two separate networks are maintained — a **local network** (actively trained) and a **target network** (slowly updated). The target network provides stable Q-value estimates for computing the TD target, which prevents the moving-target problem where the network chases its own predictions.

The target network is updated via **soft updates**:

```
θ_target = τ * θ_local + (1 - τ) * θ_target
```

### Epsilon-Greedy Policy

The agent selects actions using an ε-greedy policy. Epsilon starts at 1.0 (fully random) and decays multiplicatively by 0.995 each episode, down to a minimum of 0.01. This balances exploration and exploitation over the course of training.

---

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `BUFFER_SIZE` | 100,000 | Replay buffer capacity |
| `BATCH_SIZE` | 64 | Mini-batch size for training |
| `GAMMA` | 0.99 | Discount factor |
| `TAU` | 1e-3 | Soft update interpolation parameter |
| `LR` | 5e-4 | Learning rate (Adam optimizer) |
| `UPDATE_EVERY` | 4 | Steps between network updates |
| `eps_start` | 1.0 | Starting epsilon |
| `eps_end` | 0.01 | Minimum epsilon |
| `eps_decay` | 0.995 | Epsilon decay rate per episode |

---

## Neural Network Architecture

The Q-Network is a fully-connected neural network with the following architecture:

```
Input Layer:   37 units  (state size)
    ↓
Hidden Layer 1: 64 units + ReLU activation
    ↓
Hidden Layer 2: 64 units + ReLU activation
    ↓
Output Layer:   4 units  (action size, one Q-value per action)
```

The network takes a 37-dimensional state vector as input and outputs Q-values for each of the 4 possible actions (forward, backward, turn left, turn right).

---

## Plot of Rewards

The plot below shows the score per episode during training, along with the 100-episode rolling average. The red dashed line indicates the solve threshold of +13.

![Training Scores](scores_plot.png)

The environment was solved (average score ≥ 13 over 100 consecutive episodes) in **465 episodes** (i.e., the average score first reached 13.00 at episode 565, meaning it was solved after 465 episodes of the 100-episode window).

---

## Ideas for Future Work

Several extensions to the basic DQN could improve the agent's performance and learning speed:

1. **Double DQN** — Addresses overestimation bias in standard DQN by decoupling action selection (local network) from action evaluation (target network) when computing the TD target. This typically leads to more stable and accurate value estimates.

2. **Prioritized Experience Replay** — Instead of sampling uniformly from the replay buffer, prioritize experiences with higher TD error. This allows the agent to learn more effectively from surprising or informative transitions.

3. **Dueling DQN** — Separates the Q-network into two streams: one estimating the state value V(s) and one estimating the advantage A(s, a). This architecture can learn which states are valuable without needing to evaluate every action, improving learning efficiency.

4. **Rainbow** — Combines DQN with multiple extensions (Double DQN, Prioritized Replay, Dueling Networks, Multi-step Returns, Distributional RL, and Noisy Nets) for state-of-the-art performance on Atari benchmarks. Applying Rainbow to this navigation task could yield faster convergence and higher scores.

5. **Noisy Networks** — Replace ε-greedy exploration with parametric noise injected into the network weights. This provides a learnable exploration strategy that can adapt over time, potentially enabling more efficient exploration than a fixed decay schedule.

6. **Learning from Pixels** — Train the agent directly from raw 84×84 RGB images using a convolutional neural network (CNN) front-end. This is a much harder task but would demonstrate the agent's ability to learn from high-dimensional sensory input.
