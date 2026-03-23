"""
Train a DQN agent to navigate the Banana environment.

This script trains a Deep Q-Network (DQN) agent to collect yellow bananas
while avoiding blue bananas in a Unity ML-Agents environment. The agent
uses experience replay and fixed Q-targets.

Usage:
    python train.py

Outputs:
    - checkpoint.pth: Saved model weights after solving the environment
    - scores_plot.png: Plot of rewards per episode
"""

import sys
import os
import numpy as np
from collections import deque
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import torch

# Add the python/ directory to path for unityagents
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

from unityagents import UnityEnvironment
from dqn_agent import Agent


def dqn(env, agent, brain_name, n_episodes=2000, max_t=1000,
        eps_start=1.0, eps_end=0.01, eps_decay=0.995):
    """Train the DQN agent.

    Args:
        env: Unity environment.
        agent: DQN Agent.
        brain_name: Name of the brain to control.
        n_episodes (int): Maximum number of training episodes.
        max_t (int): Maximum number of timesteps per episode.
        eps_start (float): Starting value of epsilon for epsilon-greedy policy.
        eps_end (float): Minimum value of epsilon.
        eps_decay (float): Multiplicative decay factor for epsilon per episode.

    Returns:
        list: Scores from each episode.
    """
    scores = []                        # list containing scores from each episode
    scores_window = deque(maxlen=100)  # last 100 scores
    eps = eps_start                    # initialize epsilon

    for i_episode in range(1, n_episodes + 1):
        env_info = env.reset(train_mode=True)[brain_name]
        state = env_info.vector_observations[0]
        score = 0

        for t in range(max_t):
            action = agent.act(state, eps)
            env_info = env.step(action)[brain_name]
            next_state = env_info.vector_observations[0]
            reward = env_info.rewards[0]
            done = env_info.local_done[0]
            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            if done:
                break

        scores_window.append(score)
        scores.append(score)
        eps = max(eps_end, eps_decay * eps)  # decrease epsilon

        print('\rEpisode {}\tAverage Score: {:.2f}'.format(
            i_episode, np.mean(scores_window)), end="")
        if i_episode % 100 == 0:
            print('\rEpisode {}\tAverage Score: {:.2f}'.format(
                i_episode, np.mean(scores_window)))
        if np.mean(scores_window) >= 13.0:
            print('\nEnvironment solved in {:d} episodes!\tAverage Score: {:.2f}'.format(
                i_episode - 100, np.mean(scores_window)))
            torch.save(agent.qnetwork_local.state_dict(), 'checkpoint.pth')
            break

    return scores


def plot_scores(scores, filename='scores_plot.png'):
    """Plot and save the training scores.

    Args:
        scores (list): Scores from each episode.
        filename (str): Output filename for the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.arange(len(scores)), scores, alpha=0.6, color='steelblue', linewidth=0.8)

    # Add rolling average
    if len(scores) >= 100:
        rolling_avg = np.convolve(scores, np.ones(100) / 100, mode='valid')
        ax.plot(np.arange(99, len(scores)), rolling_avg, color='darkorange',
                linewidth=2, label='100-episode average')

    # Add solve threshold line
    ax.axhline(y=13.0, color='red', linestyle='--', linewidth=1.5,
               alpha=0.7, label='Solve threshold (+13)')

    ax.set_xlabel('Episode #', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('DQN Agent Training - Banana Navigation', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Scores plot saved to {filename}')


def main():
    # Initialize the environment
    env = UnityEnvironment(file_name="Banana.app")

    # Get the default brain
    brain_name = env.brain_names[0]
    brain = env.brains[brain_name]

    # Get environment info
    env_info = env.reset(train_mode=True)[brain_name]
    state_size = len(env_info.vector_observations[0])
    action_size = brain.vector_action_space_size

    print(f'State size:  {state_size}')
    print(f'Action size: {action_size}')

    # Create the DQN agent
    agent = Agent(state_size=state_size, action_size=action_size, seed=0)

    # Train the agent
    scores = dqn(env, agent, brain_name)

    # Plot results
    plot_scores(scores)

    # Close the environment
    env.close()


if __name__ == '__main__':
    main()
