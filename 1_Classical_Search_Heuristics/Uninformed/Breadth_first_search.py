# Imports:
# --------
import os
import shutil
import numpy as np
import imageio.v2 as imageio
from collections import deque
import matplotlib.pyplot as plt

# Setup
# -----
output_dir = "bfs_visualization"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir, exist_ok=True)

# Step 1: Grid definition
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


# Step 3: Breadth-first algorithm
# -------
def bfs(grid, start, goal):
    queue = deque([([start], start)])
    visited = set([start])
    all_paths = []

    while queue:
        path, current = queue.popleft()
        x, y = current
        all_paths.append(path)

        if current == goal:
            return path, all_paths

        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            next_step = (x + dx, y + dy)
            if is_valid_move(grid, next_step) and next_step not in visited:
                visited.add(next_step)
                queue.append((path + [next_step], next_step))

    return None, all_paths


# Step 4: Function to save figures
# -------
def save_fig(grid, path, output_dir, step):
    _, ax = plt.subplots()
    temp_grid = np.array(grid, dtype=int)
    nrows, ncols = temp_grid.shape
    ax.imshow(temp_grid, cmap='gray_r', alpha=0.5)

    # Mark inaccessible cells with a cross
    for r in range(nrows):
        for c in range(ncols):
            if temp_grid[r, c] == 0:
                ax.text(c, r, 'X', fontsize=20, ha='center', va='center', color='Black')
            elif (r, c) in path:
                ax.plot(c, r, marker='o', color='blue', markersize=10)  # Mark path

    plt.axis('off')
    plt.savefig(f"{output_dir}/step_{step}.png")
    plt.close()


# Step 5: Execute BFS and get all paths explored
# -------
_, all_paths = bfs(grid, start, goal)


# Step 6: Visualize each path explored
# -------
for step, path in enumerate(all_paths):
    save_fig(grid, path, output_dir, step)


# Step 7: Generate GIF from saved figures
# -------
images = [imageio.imread(f"{output_dir}/step_{step}.png") for step in range(len(all_paths))]
imageio.mimsave(f'{output_dir}/bfs_search_all_paths.gif', images, fps=1)
