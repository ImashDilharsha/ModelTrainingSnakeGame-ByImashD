import pygame
import numpy as np
from snake_game import SnakeGame
from ai_agent import QLearningAgent
import time

def train_and_play():
    # Initialize game
    game = SnakeGame()
    state_size = len(game.get_state())
    action_size = 4  # up, down, left, right
    
    # Initialize AI agent
    agent = QLearningAgent(state_size, action_size)
    
    # Training parameters
    episodes = 1000
    batch_size = 32
    render_interval = 50    # Render game every 50 episodes
    
    for e in range(episodes):
        game.reset()
        state = game.get_state()
        score = 0
        steps = 0
        
        while True:
            # Get action from AI
            action = agent.act(state)
            
            # Take action and get reward
            reward, done = game.step(action)
            next_state = game.get_state()
            score += reward
            steps += 1
            
            # Remember experience
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            
            # Render game periodically
            if e % render_interval == 0:
                game.render()
                pygame.time.delay(100)  # Add delay for visualization
                
                # Handle events (for closing window)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
            
            if done:
                print(f"Episode: {e}/{episodes}, Score: {score}, Steps: {steps}, Epsilon: {agent.epsilon:.2f}")
                break
            
            # Train periodically
            if len(agent.memory) > batch_size:
                agent.replay(batch_size)

    # Save the trained model
    np.save('snake_ai_qtable.npy', agent.q_table)
    print("Training complete! Q-table saved.")

def play_with_ai():
    # Load trained Q-table
    game = SnakeGame()
    state_size = len(game.get_state())
    action_size = 4
    
    # Initialize agent
    agent = QLearningAgent(state_size, action_size)
    agent.epsilon = 0.01  # Set low epsilon for less exploration
    
    # Load the trained Q-table
    agent.q_table = np.load('snake_ai_qtable.npy')
    
    # Play game
    while True:
        game.reset()
        state = game.get_state()
        score = 0
        steps = 0
        
        while True:
            # Get action from AI
            action = agent.act(state)
            
            # Take action
            reward, done = game.step(action)
            next_state = game.get_state()
            score += reward
            steps += 1
            
            # Render game
            game.render()
            pygame.time.delay(100)
            
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            
            if done:
                print(f"Score: {score}, Steps: {steps}")
                break

if __name__ == "__main__":
    # First train the AI
    print("Starting AI training...")
    train_and_play()
    
    # Then let the AI play
    print("\nAI training complete! Now watching AI play...")
    play_with_ai()
