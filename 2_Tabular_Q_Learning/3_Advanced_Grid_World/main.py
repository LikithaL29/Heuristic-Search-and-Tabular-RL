# main.py
import sys
import os
sys.path.append(os.path.dirname(__file__))

from mouse_cheese_env import create_env
from Q_learning import train_q_learning, visualize_q_table

# User settings
train = True
visualize_results = True

random_initialization = False
learning_rate = 0.1
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.1
epsilon_decay = 0.995
no_episodes = 1000

goal_coordinates = (4, 4)
hell_state_coordinates = [(2, 1), (0, 4), (4, 0), (3, 4)]

if train:
    env = create_env(goal_coordinates=goal_coordinates,
                     hell_state_coordinates=hell_state_coordinates,
                     random_initialization=random_initialization)

    train_q_learning(env=env,
                     no_episodes=no_episodes,
                     epsilon=epsilon,
                     epsilon_min=epsilon_min,
                     epsilon_decay=epsilon_decay,
                     alpha=learning_rate,
                     gamma=gamma)

if visualize_results:
    visualize_q_table(hell_state_coordinates=hell_state_coordinates,
                      goal_coordinates=goal_coordinates,
                      q_values_path="q_table.npy")
