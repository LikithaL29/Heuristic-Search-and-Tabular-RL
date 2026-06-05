# Imports:
import os
import shutil
import numpy as np
from PIL import Image
from queue import PriorityQueue
import matplotlib.pyplot as plt

# Step 1: Define the grid world and perform the search
grid = [
    [1, 1, 3, 0, 2],
    [8, 0, 1, 0, 1],
    [1, 5, 1, 0, 1],
    [8, 0, 1, 1, 1],
    [1, 1, 8, 0, 5]
]
start = (0, 0)
goal = (0, 4)
output_dir = 'greedy_search_visualization'

# Step 2: Define the heuristic (Manhattan distance)
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# Helper function to reconstruct the path from the came_from dictionary
def reconstruct_path(came_from, current):
    path = [current]
    while came_from[current] is not None:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path

# Modified visualization function to match DFS style and show the taken path
def plot_grid(grid, path, goal, filename):
    _, ax = plt.subplots()
    temp_grid = np.array(grid, dtype=int)
    nrows, ncols = temp_grid.shape
    ax.imshow(temp_grid, cmap='gray_r', alpha=0.5)
    
    # Mark obstacles with an "X" and draw blue circles for each cell in the path
    for r in range(nrows):
        for c in range(ncols):
            if temp_grid[r, c] == 0:  # Obstacle
                ax.text(c, r, 'X', fontsize=20, ha='center', va='center', color='black')
            elif (r, c) in path:
                ax.plot(c, r, marker='o', color='blue', markersize=10)
        
    plt.axis('off')
    plt.savefig(filename)
    plt.close()

# Step 4: Greedy search algorithm (unchanged search logic)
def greedy_search(grid, start, goal, output_dir):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        os.makedirs(output_dir)

    frontier = PriorityQueue()
    frontier.put((0, start))
    came_from = {start: None}

    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    step_images = []

    while not frontier.empty():
        _, current = frontier.get()
        
        # Reconstruct the current path (branch) from start to current node
        current_path = reconstruct_path(came_from, current)
        
        # Save the current state with the taken path
        filename = os.path.join(output_dir, f"step_{len(step_images)}.png")
        plot_grid(grid, current_path, goal, filename)
        step_images.append(filename)
        
        if current == goal:
            break

        for d in directions:
            neighbor = (current[0] + d[0], current[1] + d[1])
            if 0 <= neighbor[0] < len(grid) and 0 <= neighbor[1] < len(grid[0]) and grid[neighbor[0]][neighbor[1]] != 0:
                if neighbor not in came_from:
                    priority = heuristic(neighbor, goal)
                    frontier.put((priority, neighbor))
                    came_from[neighbor] = current

    return step_images

# Step 5: Create GIF images
def create_gif(image_filenames, gif_name):
    images = [Image.open(filename) for filename in image_filenames]
    images[0].save(gif_name, save_all=True, append_images=images[1:], duration=300, loop=0)

# Step 6: Execute Greedy Search and get all paths explored
image_filenames = greedy_search(grid, start, goal, output_dir)

# Step 7: Generate GIF from saved figures
gif_name = os.path.join(output_dir, 'path_to_goal.gif')
create_gif(image_filenames, gif_name)
print("GIF created and saved in directory:", gif_name)
