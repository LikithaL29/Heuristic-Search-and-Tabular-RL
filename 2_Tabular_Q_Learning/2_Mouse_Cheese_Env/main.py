# Imports:
import time
import numpy as np
from mouse_cheese_env import create_env
from Q_learning import train_q_learning, visualize_q_table

# User definitions:
# -----------------
train = False
visualize_results = False

"""
NOTE: Sometimes a fixed initializtion might push the agent to a local minimum.
In this case, it is better to use a random initialization.  
"""
random_initialization = True  # If True, the Q-table will be initialized randomly

learning_rate = 0.1  # Learning rate
gamma = 0.99  # Discount factor
epsilon = 0.5  # Exploration rate
epsilon_min = 0.1  # Minimum exploration rate
epsilon_decay = 0.990  # Decay rate for exploration
no_episodes = 2000  # Number of episodes

goal_coordinates = (6,6)

# Define all hell state coordinates as a tuple within a list
hell_state_coordinates = [(2, 1), (0, 4), (5, 2)]


# Execute:
# --------
if train:
    # Create an instance of the environment:
    # --------------------------------------
    env = create_env(goal_coordinates=goal_coordinates,
                     hell_state_coordinates=hell_state_coordinates,
                     random_initialization=random_initialization)

    # Train a Q-learning agent:
    # -------------------------
    train_q_learning(env=env,
                     no_episodes=no_episodes,
                     epsilon=epsilon,
                     epsilon_min=epsilon_min,
                     epsilon_decay=epsilon_decay,
                     alpha=learning_rate,
                     gamma=gamma)

if visualize_results:
    # Visualize the Q-table:
    # ----------------------
    visualize_q_table(hell_state_coordinates=hell_state_coordinates,
                      goal_coordinates=goal_coordinates,
                      q_values_path="q_table.npy")


def run_agent(env, q_table_path="q_table.npy"):
    # Load Q-table
    q_table = np.load(q_table_path)
    print("Q-table loaded successfully.")

    # Reset environment
    done = False
    state, _ = env.reset()
    state = tuple(state)

    total_reward = 0
    steps = 0

    while not done:
        env.render()
        time.sleep(0.5)

        # Choose best action based on Q-table
        action = np.argmax(q_table[state])
        print(f"State: {state}, Action: {action}, Q-values: {q_table[state]}")

        next_state, reward, done, info = env.step(action)
        state = tuple(next_state)
        total_reward += reward
        steps += 1

    print(f"Run complete in {steps} steps. Total reward: {total_reward}")
    env.show_message("Run Complete", subtext=f"Steps: {steps}, Reward: {round(total_reward, 2)}")
    time.sleep(2)
    env.close()


# Run the agent in the environment
env = create_env(goal_coordinates=goal_coordinates,
                     hell_state_coordinates=hell_state_coordinates,
                     random_initialization=random_initialization)
run_agent(env)


