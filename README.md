# Heuristic Search & Tabular Q-Learning

Welcome to my **Heuristic Search and Tabular Reinforcement Learning** repository. This project demonstrates foundational AI algorithms for discrete state-space exploration and pathfinding, culminating in a custom reinforcement learning environment.

---

## 📂 Repository Architecture

### `0_Basics/`
* **Focus:** Python Object-Oriented Programming (OOP) fundamentals, establishing the groundwork for robust agent architecture.

### `1_Classical_Search_Heuristics/`
* **Focus:** Foundational pathfinding and discrete state-space exploration.
* **Algorithms Implemented:**
  * **Uninformed Search:** Breadth-First Search (BFS), Depth-First Search (DFS), Uniform Cost Search (UCS).
  * **Informed Search:** Greedy Search, A* Algorithm.

### `2_Tabular_Q_Learning/`
* **Focus:** Model-free Reinforcement Learning via Tabular Q-Learning in discrete Grid-Worlds.
* **Environment:** A custom Pygame-based "Mouse, Cheese, and Cat" grid world (configurable sizes like 6x6 or 7x7).
* **Core Task:** Training an agent to navigate to target coordinates while avoiding moving obstacles and penalty states.
* **Key Mechanics:**
  * Reward shaping and random initialization to mitigate sparse rewards.
  * Q-table persistence (`q_table.npy`) for rapid policy reloading.
* **Hyperparameters:**
  * Learning Rate ($\alpha$): 0.1
  * Discount Factor ($\gamma$): 0.99
  * Exploration Rate ($\epsilon$): Decayed from 0.5 to 0.1 (decay rate: 0.990)

---

## 🚀 Execution Instructions

### Prerequisites
* Python 3.8+
* `numpy`, `pygame`

### Running the Code
To run a specific search algorithm:
```bash
cd 1_Classical_Search_Heuristics/Informed/A_star_visualization
python main.py
```

To run the Tabular Q-Learning environments:
```bash
cd 2_Tabular_Q_Learning/2_Mouse_Cheese_Env
python main.py
```
