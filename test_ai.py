import pygame
import numpy as np
from snake_game import SnakeGame
from agent import SnakeAgent

def test_trained_agent(model_path='snake_agent_episode_9000.pth'):
    """Test the trained AI agent"""
    
    # Initialize game and agent
    game = SnakeGame()
    agent = SnakeAgent(6, 4)  # 6 input features, 4 actions
    
    try:
        # Load the trained model
        agent.load(model_path)
        agent.epsilon = 0.0  # No exploration, only exploitation
        print(f"Loaded trained model: {model_path}")
    except FileNotFoundError:
        print(f"Model file {model_path} not found. Using untrained agent.")
    
    # Test the agent
    num_test_games = 5
    total_scores = []
    
    for game_num in range(num_test_games):
        game.reset()
        state = game.get_state()
        steps = 0
        max_steps = 1000
        
        print(f"\n--- Game {game_num + 1} ---")
        
        while not game.game_over and steps < max_steps:
            # Get action from agent
            action = agent.select_action(state)
            
            # Take action
            reward, done = game.step(action)
            state = game.get_state()
            
            # Render the game
            game.render()
            game.clock.tick(10)  # Control game speed
            
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            
            steps += 1
            
            if done:
                break
        
        print(f"Game {game_num + 1}: Score = {game.score}, Steps = {steps}")
        total_scores.append(game.score)
    
    # Print results
    print(f"\n=== Test Results ===")
    print(f"Average Score: {np.mean(total_scores):.2f}")
    print(f"Best Score: {max(total_scores)}")
    print(f"Worst Score: {min(total_scores)}")
    print(f"Total Games: {num_test_games}")
    
    pygame.quit()

if __name__ == '__main__':
    # Test different model checkpoints
    model_files = [
        'snake_agent_episode_9000.pth',
        'snake_agent_episode_8000.pth', 
        'snake_agent_episode_7000.pth',
        'snake_agent_episode_6000.pth',
        'snake_agent_episode_5000.pth',
        'snake_agent_episode_4000.pth',
        'snake_agent_episode_3000.pth',
        'snake_agent_episode_2000.pth',
        'snake_agent_episode_1000.pth',
        'snake_agent_episode_0.pth'
    ]
    
    for model_file in model_files:
        try:
            print(f"\n{'='*50}")
            print(f"Testing model: {model_file}")
            print(f"{'='*50}")
            test_trained_agent(model_file)
            break  # Use the first available model
        except FileNotFoundError:
            continue
    else:
        print("No trained models found. Please run train.py first.")
