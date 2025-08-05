# Snake Game with AI

A Snake game implementation with AI training using PyTorch and reinforcement learning.

## Setup Instructions

1. Install Python 3.8 or higher
2. Install the required packages:
   ```
   # First, install PyTorch
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   
   # Then install other dependencies
   pip install pygame numpy
   ```

3. Run the game:
   ```
   python snake_game.py
   ```

4. Train the AI:
   ```
   python train.py
   ```

## Features

- Attractive graphical interface with grid-based graphics
- Reinforcement learning AI using Deep Q-Network (DQN)
- Human playable mode for testing
- Automatic model saving during training
- Progress visualization during training

## How to Play

- Use arrow keys to control the snake
- Eat food to grow and score points
- Avoid hitting yourself or the walls
- Watch the AI learn and improve over time!
