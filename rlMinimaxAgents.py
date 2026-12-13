"""
RLMinimaxAgent: an Alpha-Beta Minimax Pac-Man agent whose evaluation function
is affine in hand-crafted features and whose weights are learned by
TD-Learning (reinforcement learning).

    f(s) = a1 * x1(s) + a2 * x2(s) + a3 * x3(s) + C

    x1(s): number of ghosts within a real (maze) distance of 3, found with a depth-limited DFS
    x2(s): proximity to the nearest food, 1 / (1 + BFS distance)
    x3(s): game score / 500

This file is meant to be dropped into the UC Berkeley Pac-Man "multiagent"
project (http://ai.berkeley.edu). The Pac-Man framework itself is NOT
included in this repository; see README.md.

Usage (from the framework folder):
    python pacman.py -p RLMinimaxAgent -l mediumClassic -n 10 -q
    python pacman.py -p RLMinimaxAgent -l mediumClassic -n 1000 -q -a alpha=0.00005   # training
"""

from game import Agent


# ======================================================================
# FEATURES
# ======================================================================

def count_ghosts_in_radius_dfs(game_state, radius=3):
    """
    Performs a depth-limited DFS to count the number of ghosts
    within a given radius (real distance, avoiding walls).
    """
    start_pos = game_state.getPacmanPosition()

    # Get the integer (x, y) positions of all ghosts
    ghost_positions = set([
        (int(g.getPosition()[0]), int(g.getPosition()[1]))
        for g in game_state.getGhostStates()
    ])

    walls = game_state.getWalls()

    # The stack stores tuples: (current_position, current_depth)
    stack = [(start_pos, 0)]

    # Dictionary to keep track of visited cells and the minimum distance to reach them
    visited = {start_pos: 0}
    ghosts_found = set()
    while stack:
        current_pos, current_depth = stack.pop()

        # If a ghost is on this cell, add it to our set (to avoid double counting)
        if current_pos in ghost_positions:
            ghosts_found.add(current_pos)

        # If we reach the radius limit, stop exploring this branch
        if current_depth >= radius:
            continue

        x, y = current_pos
        # The 4 possible directions for Pac-Man (Up, Down, Right, Left)
        successors = [(x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y)]

        for next_pos in successors:
            # Ensure we don't hit a wall
            if not walls[next_pos[0]][next_pos[1]]:
                # Visit the cell if it hasn't been seen before OR if a shorter path is found to reach it
                if next_pos not in visited or visited[next_pos] > current_depth + 1:
                    visited[next_pos] = current_depth + 1
                    stack.append((next_pos, current_depth + 1))

    # Return the total number of ghosts found within this perimeter
    return len(ghosts_found)


def bfs_nearest_food(game_state):
    """
    Performs a Breadth-First Search (BFS) to find the shortest real distance
    to the nearest food pellet, perfectly avoiding walls.

    Returns:
        int: The distance to the nearest food, or 0 if no food is left.
    """
    start_pos = game_state.getPacmanPosition()
    food_grid = game_state.getFood()
    walls = game_state.getWalls()

    # If there is no food left on the board, return 0 distance
    if food_grid.count() == 0:
        return 0

    # The queue stores tuples: (current_position, distance_so_far)
    queue = [(start_pos, 0)]

    # Set to keep track of visited coordinates to avoid infinite loops
    visited = {start_pos}

    while queue:
        # Pop the oldest element from the front of the queue (FIFO)
        current_pos, distance = queue.pop(0)

        # Check if the current cell contains food
        if food_grid[current_pos[0]][current_pos[1]]:
            return distance

        x, y = current_pos
        # The 4 possible directions (North, South, East, West)
        successors = [(x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y)]

        for next_pos in successors:
            # Check if the next position is not a wall and hasn't been visited
            if not walls[next_pos[0]][next_pos[1]] and next_pos not in visited:
                visited.add(next_pos)
                queue.append((next_pos, distance + 1))

    # Fallback return (should rarely be reached if food exists and is accessible)
    return 0


def get_game_score(game_state):
    """
    Retrieves the current game score to be used as a macro advantage factor.
    This encourages the agent to maximize points (eating food, capsules, and scared ghosts)
    while minimizing time spent.
    """
    return game_state.getScore()


# ======================================================================
# AGENT
# ======================================================================

class RLMinimaxAgent(Agent):
    """
    A Minimax agent with Alpha-Beta pruning using a linear (affine)
    evaluation function learned through Reinforcement Learning.

    Command-line arguments (-a):
        depth  : search depth (default 2)
        alpha  : TD learning rate (default 0.0 = frozen policy; e.g. 0.00005 to train)
    """

    def __init__(self, depth='2', alpha='0.0', discount='0.8'):
        super().__init__(0)  # Pacman is always agent index 0
        self.depth = int(depth)

        # Weights (a_1, a_2, a_3) and constant C learned after 1000 training games
        self.weights = {
            'ghost_danger': 1.9640027683602526,   # Weight a1 for DFS ghost count (x1)
            'food_distance': 3.33774733872517517,  # Weight a2 for BFS nearest food proximity (x2)
            'game_score': 3.0625351486199253       # Weight a3 for overall game score (x3)
        }
        self.constant_c = 3.955617374407798      # Constant C

        # Reinforcement learning
        self.last_state = None                   # Memory: game state from the previous turn
        self.alpha = float(alpha)                # Learning rate (0 = no learning)
        self.discount = float(discount)          # Discount factor (gamma)

    # ------------------------------------------------------------------
    def features(self, state):
        """Returns (x1, x2, x3) for a given state."""
        x1 = count_ghosts_in_radius_dfs(state)

        raw_dist = bfs_nearest_food(state)
        x2 = 1.0 if raw_dist == 0 else 1.0 / (1.0 + float(raw_dist))

        x3 = get_game_score(state) / 500
        return x1, x2, x3

    def rlEvaluationFunction(self, currentGameState):
        x1, x2, x3 = self.features(currentGameState)
        return (self.weights['ghost_danger'] * x1) + \
               (self.weights['food_distance'] * x2) + \
               (self.weights['game_score'] * x3) + \
               self.constant_c

    def td_update(self, difference):
        """Standard TD-Learning update: weight += alpha * error * feature."""
        x1_last, x2_last, x3_last = self.features(self.last_state)
        self.weights['ghost_danger'] += self.alpha * difference * x1_last
        self.weights['food_distance'] += self.alpha * difference * x2_last
        self.weights['game_score'] += self.alpha * difference * x3_last
        self.constant_c += self.alpha * difference * 1.0

    # ------------------------------------------------------------------
    def get_action(self, gameState):
        """
        Learns from the previous state using TD-Learning, then returns the minimax action
        using the affine evaluation function and Alpha-Beta pruning.
        """
        # PHASE 1: REINFORCEMENT LEARNING (weight update)
        if self.last_state is not None and self.alpha != 0.0:
            reward = gameState.getScore() - self.last_state.getScore()  # observed reward between two turns
            v_last = self.rlEvaluationFunction(self.last_state)          # U(s)
            v_current = self.rlEvaluationFunction(gameState)             # U(s')
            difference = (reward + self.discount * v_current) - v_last   # TD-error: R + gamma*U(s') - U(s)
            self.td_update(difference)

        # PHASE 2: ALPHA-BETA MINIMAX SEARCH
        def max_value(state, depth, alpha, beta):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.rlEvaluationFunction(state)

            v = float('-inf')
            for action in state.getLegalActions(0):
                v = max(v, min_value(state.generateSuccessor(0, action), depth, 1, alpha, beta))
                if v >= beta:
                    return v
                alpha = max(alpha, v)
            return v

        def min_value(state, depth, agent_index, alpha, beta):
            if state.isWin() or state.isLose():
                return self.rlEvaluationFunction(state)

            v = float('inf')
            num_agents = state.getNumAgents()

            for action in state.getLegalActions(agent_index):
                successor = state.generateSuccessor(agent_index, action)
                if agent_index < num_agents - 1:
                    v = min(v, min_value(successor, depth, agent_index + 1, alpha, beta))
                else:
                    v = min(v, max_value(successor, depth + 1, alpha, beta))
                if v <= alpha:
                    return v
                beta = min(beta, v)
            return v

        # Root of the search (with safety fallback)
        legal_actions = gameState.getLegalActions(0)
        if len(legal_actions) == 0:
            return 'Stop'

        best_action = legal_actions[0]  # never return None
        alpha = float('-inf')
        beta = float('inf')
        best_score = float('-inf')

        for action in legal_actions:
            score = min_value(gameState.generateSuccessor(0, action), 0, 1, alpha, beta)
            if score > best_score:
                best_score = score
                best_action = action
            alpha = max(alpha, best_score)

        # PHASE 3: MEMORY UPDATE FOR NEXT TURN
        self.last_state = gameState
        return best_action

    # Official Berkeley framework calls getAction(); some course versions call get_action()
    getAction = get_action

    def final(self, state):
        """
        Called by the framework at the end of each game: learns from the terminal
        reward (win / loss), prints the current weights and resets the memory.
        """
        if self.last_state is not None and self.alpha != 0.0:
            reward = state.getScore() - self.last_state.getScore()
            v_last = self.rlEvaluationFunction(self.last_state)
            difference = reward - v_last  # terminal state: no discount * U(s') term
            self.td_update(difference)

        if self.alpha != 0.0:
            print("Learned weights:",
                  f"a1={self.weights['ghost_danger']:.4f}",
                  f"a2={self.weights['food_distance']:.4f}",
                  f"a3={self.weights['game_score']:.4f}",
                  f"C={self.constant_c:.4f}")

        self.last_state = None
