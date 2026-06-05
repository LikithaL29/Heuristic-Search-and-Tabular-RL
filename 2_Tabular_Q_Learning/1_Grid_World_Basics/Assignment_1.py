import os
import sys
import pygame
import numpy as np
import gymnasium as gym

# Custom Environment
class MouseCheeseEnv(gym.Env):

    def __init__(self, grid_size) -> None:
        super().__init__()

        self.state = None
        self.done = False
        self.info = {}
        self.reward = 0
        self.cell_size = 100
        self.grid_size = grid_size

        # Goal
        self.mouse_hole = np.array([0, self.grid_size - 1])
        
        # Cheeses
        self.cheese_s_positions = [np.array([2, 2])]
        self.cheese_l_positions = [np.array([3, 3])]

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
        self.start_screen_img = pygame.image.load(os.path.join(image_dir, "start_screen.png"))
        self.end_screen_cat_img = pygame.image.load(os.path.join(image_dir, "end_screen_cat.png"))
        self.end_screen_cheese_img = pygame.image.load(os.path.join(image_dir, "end_screen_cheese.png"))
        

        # Resize images
        self.mouse_img = pygame.transform.scale(self.mouse_img, (self.cell_size, self.cell_size))
        self.cheese_s_img = pygame.transform.scale(self.cheese_s_img, (self.cell_size, self.cell_size))
        self.cheese_l_img = pygame.transform.scale(self.cheese_l_img, (self.cell_size, self.cell_size))
        self.cat_img = pygame.transform.scale(self.cat_img, (self.cell_size, self.cell_size))
        self.mouse_hole_img = pygame.transform.scale(self.mouse_hole_img, (self.cell_size, self.cell_size))
        self.cat_mouse_img = pygame.transform.scale(self.cat_mouse_img, (self.cell_size, self.cell_size))
        self.start_screen_img = pygame.transform.scale(self.start_screen_img, (self.cell_size*self.grid_size, self.cell_size*self.grid_size))
        self.end_screen_cat_img = pygame.transform.scale(self.end_screen_cat_img, (self.cell_size*self.grid_size, self.cell_size*self.grid_size))
        self.end_screen_cheese_img = pygame.transform.scale(self.end_screen_cheese_img, (self.cell_size*self.grid_size, self.cell_size*self.grid_size))

        # Add game-ending flag
        self.caught_by_cat = False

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
        self.caught_by_cat = False
        self.cheese_s_positions = [np.array([2, 2])]
        self.cheese_l_positions = [np.array([3, 3])]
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
        for cheese in self.cheese_s_positions:
            if np.array_equal(self.state, cheese):
                self.reward += 10
                self.cheese_s_positions.remove(cheese)
                break

        # Collect large cheese
        for cheese in self.cheese_l_positions:
            if np.array_equal(self.state, cheese):
                self.reward += 20
                self.cheese_l_positions.remove(cheese)
                break

        # Cat collision
        if any(np.array_equal(self.state, cat) for cat in self.cat_positions):
            self.reward = -20
            self.done = True
            self.caught_by_cat = True
            print("Caught by a cat!")

        # Reached goal
        if np.array_equal(self.state, self.mouse_hole):
            if not self.cheese_s_positions and not self.cheese_l_positions:
                self.reward += 50
                self.done = True
                print("You win! All cheese collected and reached the hole.")
            else:
                print("Reach the hole only after collecting all cheese.")

        self.info["Distance to goal"] = np.linalg.norm(self.state - self.mouse_hole)
        return self.state, self.done, self.reward, self.info

    def render(self):
        self.screen.fill((255, 255, 255))  # White background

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
        if self.caught_by_cat and self.done:
            self.screen.blit(self.cat_mouse_img, (self.state[1]*self.cell_size, self.state[0]*self.cell_size))
        else:
            self.screen.blit(self.mouse_img, (self.state[1]*self.cell_size, self.state[0]*self.cell_size))

        pygame.display.flip()

    def show_end_image(self, win: bool):
        if win:
            self.screen.blit(self.end_screen_cheese_img, (0, 0))
        else:
            self.screen.blit(self.end_screen_cat_img, (0, 0))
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

# Run the game manually
def main():
    env = MouseCheeseEnv(grid_size=5)

    # Game loop
    while True:
        # START MENU
        show_start_menu(env)

        # Set up game
        env.add_cat((2, 1))
        env.add_cat((1, 3))
        state, info = env.reset()
        clock = pygame.time.Clock()
        running = True

        while running:
            env.render()
            action = None

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP or event.key == pygame.K_w:
                        action = 0
                    elif event.key == pygame.K_DOWN or event.key == pygame.K_s:
                        action = 1
                    elif event.key == pygame.K_RIGHT or event.key == pygame.K_d:
                        action = 2
                    elif event.key == pygame.K_LEFT or event.key == pygame.K_a:
                        action = 3

            if action is not None:
                next_state, done, reward, info = env.step(action)
                print(f"Next: {next_state}, Done: {done}, Reward: {reward}, Dist: {info['Distance to goal']}")
                if done:
                    env.render()
                    pygame.time.wait(1000)
                    if env.caught_by_cat:
                        env.show_end_image(win=False)
                    else:
                        env.show_end_image(win=True)

                    wait_for_restart_or_quit(env)
                    running = False

            clock.tick(10)

def show_start_menu(env):
    waiting = True
    env.screen.blit(env.start_screen_img, (0, 0))
    pygame.display.flip()

    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    waiting = False

def wait_for_restart_or_quit(env):
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    waiting = False  # Restart game loop
                elif event.key == pygame.K_q:
                    pygame.quit()
                    sys.exit()

if __name__ == "__main__":
    main()

