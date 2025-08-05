import pygame
import random
import numpy as np

# Initialize Pygame
pygame.init()

# Constants
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
GRID_SIZE = 20
GRID_WIDTH = WINDOW_WIDTH // GRID_SIZE
GRID_HEIGHT = WINDOW_HEIGHT // GRID_SIZE

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GRAY = (128, 128, 128)

# Game class
class SnakeGame:
    def __init__(self):
        self.window = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption('Snake Game')
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.snake = [(GRID_WIDTH//2, GRID_HEIGHT//2)]
        self.direction = (0, -1)
        self.food = self._place_food()
        self.score = 0
        self.game_over = False

    def _place_food(self):
        while True:
            x = random.randint(0, GRID_WIDTH - 1)
            y = random.randint(0, GRID_HEIGHT - 1)
            if (x, y) not in self.snake:
                return (x, y)

    def step(self, action):
        # Update direction based on action
        if action == 0:  # up
            if self.direction != (0, 1):
                self.direction = (0, -1)
        elif action == 1:  # down
            if self.direction != (0, -1):
                self.direction = (0, 1)
        elif action == 2:  # left
            if self.direction != (1, 0):
                self.direction = (-1, 0)
        elif action == 3:  # right
            if self.direction != (-1, 0):
                self.direction = (1, 0)

        # Move snake
        new_head = (
            (self.snake[0][0] + self.direction[0]) % GRID_WIDTH,
            (self.snake[0][1] + self.direction[1]) % GRID_HEIGHT
        )

        # Check collision
        if new_head in self.snake:
            self.game_over = True
            return -100, True  # Large negative reward for game over

        # Add new head
        self.snake.insert(0, new_head)

        # Check food collision
        if new_head == self.food:
            self.score += 1
            self.food = self._place_food()
            reward = 10  # Positive reward for eating food
        else:
            self.snake.pop()
            reward = -1  # Small negative reward for each step

        # Check if snake is close to food
        if self._is_snake_close_to_food():
            reward += 5  # Bonus for being close to food

        return reward, self.game_over

    def _is_snake_close_to_food(self):
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        return abs(head_x - food_x) + abs(head_y - food_y) <= 2

    def get_state(self):
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        
        # Snake's head position (normalized)
        state = [head_x / GRID_WIDTH, head_y / GRID_HEIGHT]
        
        # Food position (normalized)
        state.extend([food_x / GRID_WIDTH, food_y / GRID_HEIGHT])
        
        # Direction (normalized)
        state.extend([self.direction[0], self.direction[1]])
        
        return np.array(state, dtype=np.float32)

    def render(self):
        self.window.fill(BLACK)
        
        # Draw background pattern
        for x in range(0, WINDOW_WIDTH, GRID_SIZE * 2):
            for y in range(0, WINDOW_HEIGHT, GRID_SIZE * 2):
                pygame.draw.rect(self.window, (30, 30, 30), 
                               (x, y, GRID_SIZE * 2, GRID_SIZE * 2))
        
        # Draw snake with gradient
        for i, segment in enumerate(self.snake):
            x = segment[0] * GRID_SIZE
            y = segment[1] * GRID_SIZE
            # Create gradient effect
            color = (0, 255 - (i * 10), 0)
            pygame.draw.rect(self.window, color, (x, y, GRID_SIZE, GRID_SIZE))
            # Add glow effect
            if i == 0:  # Only for head
                pygame.draw.circle(self.window, (0, 255, 0), 
                                (x + GRID_SIZE//2, y + GRID_SIZE//2), GRID_SIZE//2 + 2)
        
        # Draw food with pulsing effect
        x = self.food[0] * GRID_SIZE
        y = self.food[1] * GRID_SIZE
        pygame.draw.circle(self.window, RED, (x + GRID_SIZE//2, y + GRID_SIZE//2), GRID_SIZE//2)
        
        # Draw score with improved styling
        font = pygame.font.Font(None, 48)
        score_text = font.render(f'Score: {self.score}', True, WHITE)
        score_shadow = font.render(f'Score: {self.score}', True, (50, 50, 50))
        
        # Add shadow effect
        self.window.blit(score_shadow, (12, 12))
        self.window.blit(score_text, (10, 10))
        
        # Draw game over message
        if self.game_over:
            game_over_text = font.render('GAME OVER', True, RED)
            self.window.blit(game_over_text, 
                           (WINDOW_WIDTH//2 - game_over_text.get_width()//2, 
                            WINDOW_HEIGHT//2))
        
        pygame.display.flip()

    def play_human(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        self.step(0)
                    elif event.key == pygame.K_DOWN:
                        self.step(1)
                    elif event.key == pygame.K_LEFT:
                        self.step(2)
                    elif event.key == pygame.K_RIGHT:
                        self.step(3)
            
            self.render()
            self.clock.tick(10)

        pygame.quit()

if __name__ == '__main__':
    game = SnakeGame()
    game.play_human()
