# Imports:
# --------
import os
import shutil
import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt

# Setup:
# ------
output_dir = "dfs_visualization"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir, exist_ok=True)

# Step 1: Define the grid
# -------
"""
    0 = obstacle, 1 = accessible path, 2 = goal
"""
grid = [
    [1, 1, 1, 0, 2],
    [1, 0, 1, 0, 1],
    [1, 1, 1, 0, 1],
    [1, 0, 1, 1, 1],
    [1, 1, 1, 0, 1]
]

start = (0, 0)
goal = None
for i, row in enumerate(grid):
    for j, val in enumerate(row):
        if val == 2:
            goal = (i, j)
            break
    if goal:
        break


# Step 2: Function to check if the move is valid or not
# -------
def is_valid_move(grid, position):
    x, y = position
    if 0 <= x < len(grid) and 0 <= y < len(grid[0]) and grid[x][y] != 0:
        return True
    return False


# Step 3: Depth-first algorithm
# -------
def dfs(grid, start, goal, visited=None, path=None, all_paths=None):
    if visited is None:
        visited = set()
    if path is None:
        path = [start]
    if all_paths is None:
        all_paths = []

    visited.add(start)
    all_paths.append(list(path))  # Add a copy of the current path

    if start == goal:
        return path, all_paths

    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        next_step = (start[0] + dx, start[1] + dy)
        if is_valid_move(grid, next_step) and next_step not in visited:
            result, all_paths = dfs(
                grid, next_step, goal, visited, path + [next_step], all_paths)
            if result:
                return result, all_paths

    return None, all_paths


# Step 4: Function to save figures
# -------
def save_fig(grid, path, output_dir, step):
    _, ax = plt.subplots()
    temp_grid = np.array(grid, dtype=int)
    nrows, ncols = temp_grid.shape
    ax.imshow(temp_grid, cmap='gray_r', alpha=0.5)

    # X marks the cells that cannot be visited
    for r in range(nrows):
        for c in range(ncols):
            if temp_grid[r, c] == 0:  # Mark obstacles
                ax.text(c, r, 'X', fontsize=20, ha='center',
                        va='center', color='black')
            elif (r, c) in path:
                ax.plot(c, r, marker='o', color='blue', markersize=10)

    plt.axis('off')
    plt.savefig(f"{output_dir}/step_{step}.png")
    plt.close()


# Step 5: Execute DFS and get all paths explored
# -------
_, all_paths = dfs(grid, start, goal)


# Step 6: Visualize each path explored
# -------
for step, path in enumerate(all_paths):
    save_fig(grid, path, output_dir, step)


# Step 7: Generate GIF from saved figures
# -------
images = [imageio.imread(f"{output_dir}/step_{step}.png")
          for step in range(len(all_paths))]
imageio.mimsave(f'{output_dir}/dfs_search_all_paths.gif', images, fps=1)
