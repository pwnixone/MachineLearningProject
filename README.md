# Multi-Agent Reinforcement Learning Soccer Environment

This project implements a multi-agent reinforcement learning system for simulated robot soccer using PyTorch and PettingZoo.

## Features

- Custom soccer environment with realistic physics and game dynamics
- Multiple agents per team with individual policies
- PPO (Proximal Policy Optimization) implementation for policy learning
- Team coordination and opponent adaptation
- Visual rendering of the soccer matches
- Performance logging and visualization using TensorBoard

## Installation

1. Create a virtual environment and activate it:
```bash
python -m venv .venv
.venv\Scripts\activate  # On Windows
```

2. Install the required packages:
```bash
pip install torch gymnasium pettingzoo numpy matplotlib tensorboard pygame
```

## Project Structure

- `soccer_env.py`: Defines the soccer environment using PettingZoo's ParallelEnv
- `agent.py`: Implements the PPO agent with ActorCritic architecture
- `train.py`: Contains the training loop for the agents
- `visualize.py`: Provides visualization of trained agents playing soccer

## Usage

1. Train the agents:
```bash
python train.py
```
This will create a new directory `runs` with TensorBoard logs.

2. Monitor training progress using TensorBoard:
```bash
tensorboard --logdir=runs
```

3. Once training is complete, visualize the trained agents:
```bash
python visualize.py
```

## Environment Details

- Field size: 800x600 pixels
- 3 players per team
- Continuous action space: [move_x, move_y, kick_power, kick_direction]
- Observation space includes:
  - Agent's position and velocity
  - Ball's relative position
  - Goal's relative position
  - Teammates' relative positions
  - Opponents' relative positions

## Agent Architecture

- Shared feature extractor
- Actor network (policy) with Gaussian distribution
- Critic network (value function)
- PPO algorithm with:
  - GAE (Generalized Advantage Estimation)
  - Value function clipping
  - Adaptive learning rate

## Rewards

- Goal scoring: +10 for scoring team, -10 for conceding team
- Ball possession: proximity-based continuous reward
- Field position: encourages offensive/defensive positioning