[//]: # (Image References)

[image1]: https://user-images.githubusercontent.com/10624937/42135619-d90f2f28-7d12-11e8-8823-82b970a54d7e.gif "Trained Agent"

# Project 1: Navigation

![Trained Agent][image1]

## Project Details

In this project, a **Deep Q-Network (DQN)** agent is trained to navigate a large, square world and collect yellow bananas (+1 reward) while avoiding blue bananas (-1 reward).

**State Space:** 37 dimensions — includes the agent's velocity and ray-based perception of objects around the agent's forward direction.

**Action Space:** 4 discrete actions:
| Action | Description |
|--------|-------------|
| `0` | Move forward |
| `1` | Move backward |
| `2` | Turn left |
| `3` | Turn right |

**Solved:** The environment is considered solved when the agent achieves an **average score of +13 over 100 consecutive episodes**.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/udacity/Value-based-methods.git
cd Value-based-methods
```

### 2. Install Dependencies

Create a Python environment and install the required packages:

```bash
conda create --name drlnd python=3.6
source activate drlnd      # Linux/Mac
# activate drlnd            # Windows

cd python
pip install .
cd ..
```

This installs the `unityagents` package and all dependencies (PyTorch, NumPy, etc.).

### 3. Download the Environment

Download the Banana environment for your operating system:

- **Linux**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana_Linux.zip)
- **Mac OSX**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana.app.zip)
- **Windows (32-bit)**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana_Windows_x86.zip)
- **Windows (64-bit)**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana_Windows_x86_64.zip)

Place the downloaded file in `p1_navigation/` and unzip it.

---

## Instructions

### Train the Agent

Navigate to the `p1_navigation/` directory and run:

```bash
cd p1_navigation
python train.py
```

This will:
1. Initialize the Banana Unity environment
2. Train the DQN agent until it solves the environment (avg score ≥ 13 over 100 episodes)
3. Save the trained model weights to `checkpoint.pth`
4. Save a plot of training scores to `scores_plot.png`

Training typically takes **400–600 episodes** to solve the environment.

### Project Files

| File | Description |
|------|-------------|
| `train.py` | Main training script |
| `dqn_agent.py` | DQN agent with experience replay |
| `model.py` | PyTorch Q-Network architecture |
| `checkpoint.pth` | Saved model weights (generated after training) |
| `scores_plot.png` | Training reward plot (generated after training) |
| `Report.md` | Detailed report on the learning algorithm |

### Load Trained Weights

To load the trained model weights:

```python
from model import QNetwork
import torch

model = QNetwork(state_size=37, action_size=4, seed=0)
model.load_state_dict(torch.load('checkpoint.pth'))
```
