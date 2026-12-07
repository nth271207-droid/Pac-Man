"""Ghost controllers: RandomGhost, ChasingGhost, and Classic Pac-Man Ghosts."""

from abc import abstractmethod
import random
from typing import Dict, List, Optional, Tuple

import config
from agents.base import BaseGhost
from agents.heuristics import bfs_distance_map, manhattan_distance
from core.maze import Maze
from core.state import GameState
from core.types import Action, Position


CLASSIC_DIR_PRIORITY: Dict[Action, int] = {
    Action.NORTH: 0,
    Action.WEST: 1,
    Action.SOUTH: 2,
    Action.EAST: 3,
    Action.STOP: 4,
}


def _non_reverse_actions(
    legal_actions: List[Action], current_dir: Action
) -> List[Action]:
    """Filter out immediate reverse moves unless no other legal move exists."""
    if len(legal_actions) <= 1 or current_dir == Action.STOP:
        return legal_actions
    reverse_dir = current_dir.reverse()
    filtered = [a for a in legal_actions if a != reverse_dir]
    return filtered if filtered else legal_actions


def nearest_walkable_cell(maze: Maze, target: Position) -> Position:
    """Return target if walkable, otherwise the closest walkable maze cell."""
    if not maze.is_wall(target):
        return target

    tx, ty = target
    best_pos = maze.pacman_start
    best_key = (10**12, 10**9, 10**9)
    for y in range(1, maze.height - 1):
        row = maze.walls[y]
        for x in range(1, maze.width - 1):
            if not row[x]:
                dist_sq = (x - tx) ** 2 + (y - ty) ** 2
                key = (dist_sq, y, x)
                if key < best_key:
                    best_key = key
                    best_pos = (x, y)
    return best_pos


def is_scatter_wave(steps: int) -> bool:
    """Classic alternating Scatter/Chase wave schedule based on step count."""
    scatter = config.CLASSIC_SCATTER_STEPS
    chase = config.CLASSIC_CHASE_STEPS
    cycle = scatter + chase
    if steps < 2 * cycle:
        return (steps % cycle) < scatter
    # Wave 3: short 6-step scatter, then permanent chase
    return steps < (2 * cycle + 6)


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


class ClassicGhost(BaseGhost):
    """Base controller for classic Pac-Man ghosts using target tiles and BFS pathfinding."""

    name = "ClassicGhost"

    @abstractmethod
    def scatter_corner(self, state: GameState) -> Position:
        """Return the ghost's home scatter corner tile."""
        raise NotImplementedError

    @abstractmethod
    def chase_target(self, state: GameState, ghost_index: int) -> Position:
        """Return the ghost's target tile during Chase mode."""
        raise NotImplementedError

    def is_angry(self, state: GameState) -> bool:
        """Return True if this ghost is in Cruise Elroy / Angry mode."""
        return False

    def get_mode(self, state: GameState, ghost_index: int) -> str:
        """Return current behavioral mode: FRIGHTENED, ANGRY, SCATTER, or CHASE."""
        ghost = state.ghosts[ghost_index - 1]
        if ghost.is_scared:
            return "FRIGHTENED"
        if self.is_angry(state):
            return "ANGRY"
        if is_scatter_wave(state.steps):
            return "SCATTER"
        return "CHASE"

    def get_target_tile(self, state: GameState, ghost_index: int) -> Position:
        """Return active target tile depending on Chase/Scatter/Angry state."""
        if self.is_angry(state) or not is_scatter_wave(state.steps):
            return self.chase_target(state, ghost_index)
        return self.scatter_corner(state)

    def get_action(
        self, state: GameState, ghost_index: int, rng: random.Random
    ) -> Action:
        legal = state.get_legal_actions(ghost_index)
        if not legal:
            return Action.STOP

        ghost = state.ghosts[ghost_index - 1]

        # Frightened mode: maximize BFS shortest-path distance from Pac-Man
        if ghost.is_scared:
            candidates = _non_reverse_actions(legal, ghost.direction)
            pacman_dist = bfs_distance_map(state.maze, state.pacman_pos)
            scored = [
                (
                    action,
                    pacman_dist.get(
                        action.apply(ghost.pos),
                        manhattan_distance(action.apply(ghost.pos), state.pacman_pos),
                    ),
                )
                for action in candidates
            ]
            max_dist = max(dist for _, dist in scored)
            best_actions = [action for action, dist in scored if dist == max_dist]
            return rng.choice(best_actions)

        candidates = (
            legal
            if self.is_angry(state)
            else _non_reverse_actions(legal, ghost.direction)
        )
        raw_target = self.get_target_tile(state, ghost_index)
        walkable_target = nearest_walkable_cell(state.maze, raw_target)
        dist_map = bfs_distance_map(state.maze, walkable_target)
        tx, ty = raw_target

        def _rank_action(action: Action) -> Tuple[int, int, int]:
            nxt = action.apply(ghost.pos)
            bfs_dist = dist_map.get(nxt, 10**9)
            euclid_sq = (nxt[0] - tx) ** 2 + (nxt[1] - ty) ** 2
            return (bfs_dist, euclid_sq, CLASSIC_DIR_PRIORITY.get(action, 9))

        return min(candidates, key=_rank_action)


class BlinkyGhost(ClassicGhost):
    """Blinky (Red): chases Pac-Man directly; enters Angry mode when few dots remain."""

    name = "Blinky"

    def __init__(self, angry_dot_threshold: Optional[int] = None) -> None:
        self.angry_dot_threshold = angry_dot_threshold

    def is_angry(self, state: GameState) -> bool:
        threshold = (
            self.angry_dot_threshold
            if self.angry_dot_threshold is not None
            else max(5, len(state.maze.initial_foods) // 5)
        )
        return 0 < len(state.foods) <= threshold

    def scatter_corner(self, state: GameState) -> Position:
        return (state.width - 2, 1)

    def chase_target(self, state: GameState, ghost_index: int) -> Position:
        return state.pacman_pos


class PinkyGhost(ClassicGhost):
    """Pinky (Pink): targets 4 tiles ahead of Pac-Man (including original UP bug)."""

    name = "Pinky"

    def scatter_corner(self, state: GameState) -> Position:
        return (1, 1)

    def chase_target(self, state: GameState, ghost_index: int) -> Position:
        px, py = state.pacman_pos
        if state.pacman_dir == Action.NORTH:
            # Original arcade overflow bug: 4 tiles up and 4 tiles left
            return (px - 4, py - 4)
        dx, dy = state.pacman_dir.to_vector()
        return (px + 4 * dx, py + 4 * dy)


class InkyGhost(ClassicGhost):
    """Inky (Cyan): doubles vector from Blinky to 2 tiles ahead of Pac-Man."""

    name = "Inky"

    def scatter_corner(self, state: GameState) -> Position:
        return (state.width - 2, state.height - 2)

    def chase_target(self, state: GameState, ghost_index: int) -> Position:
        px, py = state.pacman_pos
        dx, dy = state.pacman_dir.to_vector()
        pivot_x = px + 2 * dx
        pivot_y = py + 2 * dy
        bx, by = state.ghosts[0].pos
        return (2 * pivot_x - bx, 2 * pivot_y - by)


class ClydeGhost(ClassicGhost):
    """Clyde (Orange): chases Pac-Man outside 8-tile radius, scatters when within 8."""

    name = "Clyde"

    def scatter_corner(self, state: GameState) -> Position:
        return (1, state.height - 2)

    def chase_target(self, state: GameState, ghost_index: int) -> Position:
        gx, gy = state.ghosts[ghost_index - 1].pos
        px, py = state.pacman_pos
        if (gx - px) ** 2 + (gy - py) ** 2 > 64:
            return state.pacman_pos
        return self.scatter_corner(state)


def create_classic_ghosts(num_ghosts: int) -> List[ClassicGhost]:
    """Create the classic Blinky/Pinky/Inky/Clyde controller list for a map."""
    templates: Tuple[ClassicGhost, ...] = (
        BlinkyGhost(),
        PinkyGhost(),
        InkyGhost(),
        ClydeGhost(),
    )
    return [templates[i % len(templates)] for i in range(num_ghosts)]


class ClassicGhostTeam(BaseGhost):
    """Dispatcher delegating each ghost index to Blinky, Pinky, Inky, or Clyde."""

    name = "ClassicGhosts"

    def __init__(self, blinky_angry_threshold: Optional[int] = None) -> None:
        self.roster: Tuple[ClassicGhost, ...] = (
            BlinkyGhost(angry_dot_threshold=blinky_angry_threshold),
            PinkyGhost(),
            InkyGhost(),
            ClydeGhost(),
        )

    def get_ghost(self, ghost_index: int) -> ClassicGhost:
        """Return the ClassicGhost personality assigned to 1-based ghost_index."""
        return self.roster[(ghost_index - 1) % len(self.roster)]

    def get_action(
        self, state: GameState, ghost_index: int, rng: random.Random
    ) -> Action:
        return self.get_ghost(ghost_index).get_action(state, ghost_index, rng)

    def get_targets(self, state: GameState) -> List[Tuple[int, Position]]:
        """Return [(0-based ghost idx, walkable target cell)] for UI visualization."""
        targets: List[Tuple[int, Position]] = []
        for idx, ghost in enumerate(state.ghosts):
            controller = self.get_ghost(idx + 1)
            raw_target = (
                state.pacman_pos
                if ghost.is_scared
                else controller.get_target_tile(state, idx + 1)
            )
            targets.append((idx, nearest_walkable_cell(state.maze, raw_target)))
        return targets

    def get_team_status(self, state: GameState) -> str:
        """Return concise mode summary for the Dashboard."""
        if not state.ghosts:
            return "NONE"
        blinky = self.get_ghost(1)
        if blinky.is_angry(state):
            return "ANGRY"
        if all(g.is_scared for g in state.ghosts):
            return "FRIGHTENED"
        return "SCATTER" if is_scatter_wave(state.steps) else "CHASE"
