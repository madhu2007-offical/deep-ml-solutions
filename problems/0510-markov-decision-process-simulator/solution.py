import numpy as np


def simulate_mdp(P, R, policy, start_state, terminal_states, gamma, num_episodes, max_steps, seed=42):
    """
    Simulate episodes in an MDP and compute discounted returns.
    
    Args:
        P: Transition probabilities, shape (n_states, n_actions, n_states)
        R: Rewards, shape (n_states, n_actions, n_states)
        policy: Stochastic policy, shape (n_states, n_actions)
        start_state: Initial state for each episode
        terminal_states: List of terminal state indices
        gamma: Discount factor
        num_episodes: Number of episodes to simulate
        max_steps: Maximum steps per episode
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (episode_returns, average_return)
    """
    np.random.seed(seed)

    n_states = P.shape[0]
    n_actions = P.shape[1]
    terminal_set = set(terminal_states)
    episode_returns = []

    for _ in range(num_episodes):
        state = start_state
        discounted_return = 0.0
        discount = 1.0

        for _ in range(max_steps):
            if state in terminal_set:
                break

            action = np.random.choice(n_actions, p=policy[state])
            next_state = np.random.choice(n_states, p=P[state, action])
            reward = R[state, action, next_state]

            discounted_return += discount * reward
            discount *= gamma
            state = next_state

        episode_returns.append(round(float(discounted_return), 4))

    average_return = round(float(np.mean(episode_returns)), 4)
    return episode_returns, average_return