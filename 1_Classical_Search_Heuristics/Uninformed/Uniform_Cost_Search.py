# Imports:
import os
import heapq
import shutil
import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt

# Setup
output_dir = "ucs_visualization"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir)

# Step 1: Grid definition
grid = [
    [1, 1, 3, 0, 2],
    [8, 0, 1, 0, 1],
    [1, 5, 1, 0, 1],
    [8, 0, 1, 1, 1],
    [1, 1, 8, 0, 5]
]
start = (0, 0)
goal = (0, 4)

# Step 2: Function to check if the move is valid or not
def is_valid_move(grid, position):
    x, y = position
    if 0 <= x < len(grid) and 0 <= y < len(grid[0]) and grid[x][y] != 0:
        return True
    return False

# Modified visualization function for UCS to mirror DFS style and highlight the goal in green
def save_fig(grid, path, output_dir, step, goal):
    _, ax = plt.subplots()
    temp_grid = np.array(grid, dtype=int)
    nrows, ncols = temp_grid.shape
    ax.imshow(temp_grid, cmap='gray_r', alpha=0.5)
    
    for r in range(nrows):
        for c in range(ncols):
            if temp_grid[r, c] == 0:  # Obstacle
                ax.text(c, r, 'X', fontsize=20, ha='center', va='center', color='black')
            elif (r, c) in path:
                ax.plot(c, r, marker='o', color='blue', markersize=10)
                
    plt.axis('off')
    plt.savefig(f"{output_dir}/step_{step}.png")
    plt.close()

# Modified UCS algorithm to store only the current branch at each expansion
def ucs(grid, start, goal):
    queue = [(0, start, [start])]  # (cost, position, path)
    visited = set()
    all_paths = []  # For visualization, store the current branch for each step

    while queue:
        cost, current, path = heapq.heappop(queue)
        if current == goal:
            all_paths.append(path)  # Save the final branch
            return path, all_paths
        if current not in visited:
            visited.add(current)
            all_paths.append(path)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_step = (current[0] + dx, current[1] + dy)
                if is_valid_move(grid, next_step) and next_step not in visited:
                    new_cost = cost + grid[next_step[0]][next_step[1]]
                    heapq.heappush(queue, (new_cost, next_step, path + [next_step]))
    return None, all_paths

# Execute UCS and get the final path and the list of branches (current path snapshots)
path, all_paths = ucs(grid, start, goal)

# Visualize each branch explored
for step, branch in enumerate(all_paths):
    save_fig(grid, branch, output_dir, step, goal)

# Generate GIF from saved figures
images = [imageio.imread(f"{output_dir}/step_{step}.png") for step in range(len(all_paths))]
imageio.mimsave(f'{output_dir}/ucs_search_with_costs.gif', images, fps=1)
