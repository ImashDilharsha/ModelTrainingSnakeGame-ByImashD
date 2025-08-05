import numpy as np
import pygame
from snake_game import SnakeGame
from agent import SnakeAgent

# Initialize game and agent
input_size = 6  # [head_x, head_y, food_x, food_y, direction_x, direction_y]
output_size = 4  # [up, down, left, right]

game = SnakeGame()
agent = SnakeAgent(input_size, output_size)

# Training parameters
num_episodes = 10000
max_steps = 200

# Training loop
for episode in range(num_episodes):
    game.reset()
    state = game.get_state()
    total_reward = 0
    
    for step in range(max_steps):
        # Select action
        action = agent.select_action(state)
        
        # Take action
        reward, done = game.step(action)
        next_state = game.get_state()
        
        # Store experience
        agent.store_experience(state, action, reward, next_state, done)
        
        # Train agent
        agent.train()
        
        # Update state
        state = next_state
        total_reward += reward
        
        # Render game
        game.render()
        
        if done:
            break
    
    # Print training progress
    if episode % 100 == 0:
        print(f'Episode: {episode}, Score: {game.score}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.2f}')
    
    # Save model periodically
    if episode % 1000 == 0:
        agent.save(f'snake_agent_episode_{episode}.pth')

print('Training complete!')
