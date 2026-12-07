"""Heuristic functions, BFS maze distance maps, and state evaluation."""

from collections import deque
from typing import Collection, Dict, List

from core.maze import Maze
from core.state import GameState
from core.types import Action, Position


def manhattan_distance(a: Position, b: Position) -> int:
    """Return L1 Manhattan distance between two grid positions."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def nearest_food_manhattan(pos: Position, foods: Collection[Position]) -> int:
    """Return Manhattan distance from pos to the closest food, or 0 if empty."""
    if not foods:
        return 0
    return min(manhattan_distance(pos, food) for food in foods)


def mst_food_heuristic(pos: Position, foods: Collection[Position]) -> int:
    """Admissible and consistent heuristic: distance to nearest food + Prim's MST over foods."""
    count = len(foods)
    if count == 0:
        return 0
    if count == 1:
        only_food = next(iter(foods))
        return manhattan_distance(pos, only_food)

    food_list: List[Position] = list(foods)
    # Prim's algorithm over complete Manhattan graph of remaining foods
    in_tree = [False] * count
    min_edge = [10**9] * count
    min_edge[0] = 0
    mst_weight = 0

    for _ in range(count):
        u = -1
        best = 10**9
        for i in range(count):
            if not in_tree[i] and min_edge[i] < best:
                best = min_edge[i]
                u = i
        in_tree[u] = True
        mst_weight += best

        ux, uy = food_list[u]
        for v in range(count):
            if not in_tree[v]:
                vx, vy = food_list[v]
                d = abs(ux - vx) + abs(uy - vy)
                if d < min_edge[v]:
                    min_edge[v] = d

    return nearest_food_manhattan(pos, food_list) + mst_weight


def bfs_distance_map(maze: Maze, start: Position) -> Dict[Position, int]:
    """Compute shortest-path grid distances from start to all reachable cells."""
    distances: Dict[Position, int] = {start: 0}
    queue = deque([start])
    while queue:
        curr = queue.popleft()
        curr_dist = distances[curr]
        for _, next_pos in maze.get_neighbors(curr):
            if next_pos not in distances:
                distances[next_pos] = curr_dist + 1
                queue.append(next_pos)
    return distances


def evaluation_function(state: GameState) -> float:
    """Heuristic state evaluation for Reflex, Minimax, Alpha-Beta, and Expectimax."""
    if state.is_win():
        return 10000.0 + float(state.score)
    if state.is_lose():
        return -10000.0 + float(state.score)

    value = float(state.score)
    pacman_pos = state.pacman_pos

    # Food progress & proximity incentive
    value -= 4.0 * len(state.foods)
    if state.foods:
        min_food_dist = nearest_food_manhattan(pacman_pos, state.foods)
        value += 10.0 / (min_food_dist + 1.0)

    # Encourage consuming capsules when available
    value -= 15.0 * len(state.capsules)

    # Ghost safety & scared-ghost pursuit
    for ghost in state.ghosts:
        dist = manhattan_distance(pacman_pos, ghost.pos)
        if ghost.is_scared:
            if ghost.scared_timer > dist:
                value += 35.0 / (dist + 1.0)
        else:
            if dist == 0:
                value -= 1000.0
            elif dist == 1:
                value -= 250.0
            elif dist == 2:
                value -= 40.0
            elif dist == 3:
                value -= 8.0

    # Slight penalty for standing still to discourage stalling
    if state.pacman_dir == Action.STOP:
        value -= 5.0

    return value
