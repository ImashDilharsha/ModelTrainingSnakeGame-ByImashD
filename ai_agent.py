import numpy as np
import random
from collections import deque
import snake_game

class QLearningAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.gamma = 0.95    # discount rate
        self.epsilon = 1.0   # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.1
        self.q_table = np.zeros((state_size, action_size))

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        return np.argmax(self.q_table[state])

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                target = (reward + self.gamma * 
                         np.max(self.q_table[next_state]))
            
            self.q_table[state, action] = (1 - self.learning_rate) * self.q_table[state, action] + \
                                         self.learning_rate * target

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

def train():
    game = snake_game.SnakeGame()
    state_size = len(game.get_state())
    action_size = 4  # up, down, left, right
    agent = QLearningAgent(state_size, action_size)
    episodes = 1000
    batch_size = 32
    
    for e in range(episodes):
        game.reset()
        state = game.get_state()
        score = 0
        
        while True:
            action = agent.act(state)
            reward, done = game.step(action)
            next_state = game.get_state()
            score += reward
            
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            
            if done:
                print(f"Episode: {e}/{episodes}, Score: {score}, Epsilon: {agent.epsilon:.2f}")
                break
            
            agent.replay(batch_size)

if __name__ == "__main__":
    train()
