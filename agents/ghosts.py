"""Ghost controllers: RandomGhost and probabilistic ChasingGhost."""

import random
from typing import List

from agents.base import BaseGhost
from agents.heuristics import bfs_distance_map, manhattan_distance
from core.state import GameState
from core.types import Action


def _non_reverse_actions(
    legal_actions: List[Action], current_dir: Action
) -> List[Action]:
    """Filter out immediate reverse moves unless no other legal move exists."""
    if len(legal_actions) <= 1 or current_dir == Action.STOP:
        return legal_actions
    reverse_dir = current_dir.reverse()
    filtered = [a for a in legal_actions if a != reverse_dir]
    return filtered if filtered else legal_actions


class RandomGhost(BaseGhost):
    """Uniform random ghost controller that avoids immediate backtracking when possible."""

    name = "RandomGhost"

    def get_action(
        self, state: GameState, ghost_index: int, rng: random.Random
    ) -> Action:
        legal = state.get_legal_actions(ghost_index)
        if not legal:
            return Action.STOP
        ghost = state.ghosts[ghost_index - 1]
        candidates = _non_reverse_actions(legal, ghost.direction)
        return rng.choice(candidates)


class ChasingGhost(BaseGhost):
    """Probabilistic ghost: 80% optimal chase/flee (BFS/Manhattan), 20% random."""

    name = "ChasingGhost"

    def __init__(self, chase_prob: float = 0.8, use_bfs: bool = True) -> None:
        self.chase_prob = chase_prob
        self.use_bfs = use_bfs

    def get_action(
        self, state: GameState, ghost_index: int, rng: random.Random
    ) -> Action:
        legal = state.get_legal_actions(ghost_index)
        if not legal:
            return Action.STOP

        ghost = state.ghosts[ghost_index - 1]
        candidates = _non_reverse_actions(legal, ghost.direction)

        # Exploratory random move with probability (1 - chase_prob)
        if rng.random() >= self.chase_prob:
            return rng.choice(candidates)

        dist_map = (
            bfs_distance_map(state.maze, state.pacman_pos) if self.use_bfs else None
        )

        def _score_action(action: Action) -> int:
            next_pos = action.apply(ghost.pos)
            if dist_map is not None and next_pos in dist_map:
                return dist_map[next_pos]
            return manhattan_distance(next_pos, state.pacman_pos)

        scored = [(action, _score_action(action)) for action in candidates]
        if ghost.is_scared:
            target_dist = max(dist for _, dist in scored)
        else:
            target_dist = min(dist for _, dist in scored)

        best_actions = [action for action, dist in scored if dist == target_dist]
        return rng.choice(best_actions)
