import os
import sys
import pygame
import numpy as np
import gymnasium as gym

# Custom Environment
class MouseCheeseEnv(gym.Env):

    def __init__(self, grid_size=7, goal_coordinates=(6, 6), random_initialization=False) -> None:
        super().__init__()

        self.state = None
        self.done = False
        self.info = {}
        self.reward = 0
        self.cell_size = 100
        self.grid_size = grid_size

        # Goal
        self.mouse_hole = np.array(goal_coordinates)

        # Cheeses
        self.cheese_s_positions = [np.array([1, 1])]
        self.cheese_l_positions = [np.array([3, 2])]

        self.random_initialization = random_initialization

        self.cat_positions = []

        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(low=0, high=4, shape=(2,), dtype=np.int32)

        image_dir = os.path.join(os.path.dirname(__file__), "images")
        self.mouse_img = pygame.image.load(os.path.join(image_dir, "mouse_straight.png"))
        self.cheese_s_img = pygame.image.load(os.path.join(image_dir, "cheese_s.png"))
        self.cheese_l_img = pygame.image.load(os.path.join(image_dir, "cheese_l.png"))
        self.cat_img = pygame.image.load(os.path.join(image_dir, "cat_waiting.png"))
        self.mouse_hole_img = pygame.image.load(os.path.join(image_dir, "mouse_hole.png"))
        self.cat_mouse_img = pygame.image.load(os.path.join(image_dir, "cat_mouse.png"))
        self.background_img = pygame.image.load(os.path.join(image_dir, "background.png"))

        # Resize images
        self.mouse_img = pygame.transform.scale(self.mouse_img, (self.cell_size, self.cell_size))
        self.cheese_s_img = pygame.transform.scale(self.cheese_s_img, (self.cell_size, self.cell_size))
        self.cheese_l_img = pygame.transform.scale(self.cheese_l_img, (self.cell_size, self.cell_size))
        self.cat_img = pygame.transform.scale(self.cat_img, (self.cell_size, self.cell_size))
        self.mouse_hole_img = pygame.transform.scale(self.mouse_hole_img, (self.cell_size, self.cell_size))
        self.cat_mouse_img = pygame.transform.scale(self.cat_mouse_img, (self.cell_size, self.cell_size))
        self.background_img = pygame.transform.scale(self.background_img, 
                        (self.cell_size * self.grid_size, self.cell_size * self.grid_size))

        def show_message(self, text, color=(0, 0, 0)):
            message = self.font.render(text, True, color)
            text_rect = message.get_rect(center=(self.screen.get_width()//2, self.screen.get_height()//2))
            self.screen.blit(message, text_rect)
            pygame.display.flip()

        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont("Arial", 48)
        self.small_font = pygame.font.SysFont("Arial", 28)

        self.screen = pygame.display.set_mode((self.cell_size*self.grid_size, self.cell_size*self.grid_size))
        pygame.display.set_caption("Mouse and Cheese Game")

    def add_cat(self, coordinates):
        self.cat_positions.append(np.array(coordinates))

    def reset(self):
        self.state = np.array([0, 0])
        self.done = False
        self.reward = 0
        self.cheese_s_positions = [np.array([1, 1]), np.array([2, 3])]
        self.cheese_l_positions = [np.array([4, 3]), np.array([5, 5])]
        self.info["Distance to cheese"] = np.linalg.norm(self.state - self.mouse_hole)
        return self.state, self.info

    def step(self, action):
        if action == 0 and self.state[0] > 0:  # Up
            self.state[0] -= 1
        elif action == 1 and self.state[0] < self.grid_size - 1:  # Down
            self.state[0] += 1
        elif action == 2 and self.state[1] < self.grid_size - 1:  # Right
            self.state[1] += 1
        elif action == 3 and self.state[1] > 0:  # Left
            self.state[1] -= 1

        # Reward logic
        self.reward = -0.01  # Small penalty to encourage efficiency

        # Collect small cheese
        # Collect small cheese
        for i, cheese in enumerate(self.cheese_s_positions):
            if np.array_equal(self.state, cheese):
                self.reward += 10
                del self.cheese_s_positions[i]
                break

        # Collect large cheese
        for i, cheese in enumerate(self.cheese_l_positions):
            if np.array_equal(self.state, cheese):
                self.reward += 20
                del self.cheese_l_positions[i]
                break


        # Cat collision
        if any(np.array_equal(self.state, cat) for cat in self.cat_positions):
            self.reward += -5  # Penalty for being caught by a cat
            print("Cat encountered! Be careful.")

        # Reached goal
        if np.array_equal(self.state, self.mouse_hole):
            if not self.cheese_s_positions and not self.cheese_l_positions:
                self.reward += 50
                self.done = True
                print("You win! All cheese collected and reached the hole.")
            else:
                print("Reach the hole only after collecting all cheese.")

        self.info["Distance to goal"] = np.linalg.norm(self.state - self.mouse_hole)
        
        return self.state, self.reward, self.done, self.info


    def render(self):
        self.screen.blit(self.background_img, (0, 0))

        # Draw grid
        for col in range(self.grid_size):
            for row in range(self.grid_size):
                cell = pygame.Rect(col * self.cell_size, row * self.cell_size,
                                   self.cell_size, self.cell_size)
                pygame.draw.rect(self.screen, (200, 200, 200), cell, 1)

        # Draw mouse hole
        self.screen.blit(self.mouse_hole_img, (self.mouse_hole[1]*self.cell_size, self.mouse_hole[0]*self.cell_size))

        # Draw cheeses
        for cheese in self.cheese_s_positions:
            self.screen.blit(self.cheese_s_img, (cheese[1]*self.cell_size, cheese[0]*self.cell_size))
        for cheese in self.cheese_l_positions:
            self.screen.blit(self.cheese_l_img, (cheese[1]*self.cell_size, cheese[0]*self.cell_size))

        # Draw cats
        for cat in self.cat_positions:
            self.screen.blit(self.cat_img, (cat[1]*self.cell_size, cat[0]*self.cell_size))
        
        # Draw cat_mouse image
        if any(np.array_equal(self.state, cat) for cat in self.cat_positions):
            # If mouse is on the same cell as a cat, show cat_mouse image
            self.screen.blit(self.cat_mouse_img, (self.state[1]*self.cell_size, self.state[0]*self.cell_size))
        else:
            self.screen.blit(self.mouse_img, (self.state[1]*self.cell_size, self.state[0]*self.cell_size))


        pygame.display.flip()
    

    def show_message(self, text, color=(0, 0, 0), subtext=""):
        self.screen.fill((255, 255, 255))
        main_text = self.font.render(text, True, color)
        main_rect = main_text.get_rect(center=(self.screen.get_width() // 2, self.screen.get_height() // 2 - 30))
        self.screen.blit(main_text, main_rect)

        if subtext:
            sub_text = self.small_font.render(subtext, True, (50, 50, 50))
            sub_rect = sub_text.get_rect(center=(self.screen.get_width() // 2, self.screen.get_height() // 2 + 30))
            self.screen.blit(sub_text, sub_rect)

        pygame.display.flip()


    def close(self):
        pygame.quit()

def create_env(goal_coordinates=(6,6), hell_state_coordinates=[], random_initialization=False):
    env = MouseCheeseEnv(grid_size=7, goal_coordinates=goal_coordinates)
    
    for coord in hell_state_coordinates:
        env.add_cat(coord)
    
    return env


