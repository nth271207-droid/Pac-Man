"""Immutable GameState with zero-deepcopy transitions and core Pac-Man rules."""

from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, List, Sequence, Set, Tuple, Union

import config
from core.maze import Maze
from core.types import CARDINAL_ACTIONS, Action, GhostState, Position


@dataclass(frozen=True, slots=True)
class GameState:
    """Game state sharing immutable Maze walls without copy.deepcopy."""

    maze: Maze
    pacman_pos: Position
    foods: FrozenSet[Position]
    capsules: FrozenSet[Position]
    ghosts: Tuple[GhostState, ...]
    score: int = 0
    steps: int = 0
    max_steps: int = config.MAX_STEPS
    won: bool = False
    lost: bool = False
    pacman_dir: Action = Action.STOP

    @classmethod
    def from_maze(cls, maze: Maze, max_steps: int = config.MAX_STEPS) -> "GameState":
        """Create the initial GameState from a parsed Maze."""
        ghosts = tuple(
            GhostState(pos=pos, start_pos=pos, scared_timer=0, direction=Action.STOP)
            for pos in maze.ghost_starts
        )
        return cls(
            maze=maze,
            pacman_pos=maze.pacman_start,
            foods=maze.initial_foods,
            capsules=maze.initial_capsules,
            ghosts=ghosts,
            score=0,
            steps=0,
            max_steps=max_steps,
            won=False,
            lost=False,
            pacman_dir=Action.STOP,
        )

    @classmethod
    def from_file(
        cls, path: Union[str, Path], max_steps: int = config.MAX_STEPS
    ) -> "GameState":
        """Load a Maze from file and return its initial GameState."""
        return cls.from_maze(Maze.from_file(path), max_steps=max_steps)

    @property
    def walls(self) -> Tuple[Tuple[bool, ...], ...]:
        """Shared immutable wall matrix walls[y][x]."""
        return self.maze.walls

    @property
    def width(self) -> int:
        """Maze width in grid cells."""
        return self.maze.width

    @property
    def height(self) -> int:
        """Maze height in grid cells."""
        return self.maze.height

    @property
    def num_ghosts(self) -> int:
        """Number of ghosts in the game."""
        return len(self.ghosts)

    @property
    def num_agents(self) -> int:
        """Total number of agents (1 Pac-Man + N ghosts)."""
        return 1 + len(self.ghosts)

    def get_agent_position(self, agent_index: int) -> Position:
        """Return position of agent 0 (Pac-Man) or ghost >= 1."""
        self._validate_agent_index(agent_index)
        if agent_index == 0:
            return self.pacman_pos
        return self.ghosts[agent_index - 1].pos

    def clone(self) -> "GameState":
        """Return a shallow structural copy sharing the immutable Maze."""
        return GameState(
            maze=self.maze,
            pacman_pos=self.pacman_pos,
            foods=self.foods,
            capsules=self.capsules,
            ghosts=self.ghosts,
            score=self.score,
            steps=self.steps,
            max_steps=self.max_steps,
            won=self.won,
            lost=self.lost,
            pacman_dir=self.pacman_dir,
        )

    def is_win(self) -> bool:
        """Return True if Pac-Man has won the game."""
        return self.won

    def is_lose(self) -> bool:
        """Return True if Pac-Man has lost the game."""
        return self.lost

    def is_terminal(self) -> bool:
        """Return True if the game has ended in a win or loss."""
        return self.won or self.lost

    def get_legal_actions(self, agent_index: int) -> List[Action]:
        """Return legal movement actions for Pac-Man (0) or Ghost (>= 1)."""
        self._validate_agent_index(agent_index)
        if self.is_terminal():
            return []

        if agent_index == 0:
            legal = [
                action
                for action in CARDINAL_ACTIONS
                if not self.maze.is_wall(action.apply(self.pacman_pos))
            ]
            legal.append(Action.STOP)
            return legal

        ghost_pos = self.ghosts[agent_index - 1].pos
        legal = [
            action
            for action in CARDINAL_ACTIONS
            if not self.maze.is_wall(action.apply(ghost_pos))
        ]
        return legal if legal else [Action.STOP]

    def generate_successor(self, agent_index: int, action: Action) -> "GameState":
        """Return the successor GameState after a single agent takes an action."""
        self._validate_agent_index(agent_index)
        if self.is_terminal():
            raise ValueError("Cannot generate successor from a terminal GameState.")

        legal_actions = self.get_legal_actions(agent_index)
        if action not in legal_actions:
            raise ValueError(
                f"Illegal action {action} for agent {agent_index}; legal={legal_actions}"
            )

        if agent_index == 0:
            return self._apply_pacman_move(action)
        return self._apply_ghost_move(agent_index - 1, action)

    def step(
        self, pacman_action: Action, ghost_actions: Sequence[Action]
    ) -> "GameState":
        """Advance a full simultaneous turn (Pac-Man + all ghosts) with swap collision detection."""
        if self.is_terminal():
            raise ValueError("Cannot step a terminal GameState.")
        if len(ghost_actions) != len(self.ghosts):
            raise ValueError(
                f"Expected {len(self.ghosts)} ghost actions, got {len(ghost_actions)}."
            )

        legal_pacman = self.get_legal_actions(0)
        if pacman_action not in legal_pacman:
            raise ValueError(
                f"Illegal Pac-Man action {pacman_action}; legal={legal_pacman}"
            )

        new_ghost_positions: List[Position] = []
        for idx, ghost_action in enumerate(ghost_actions):
            legal_ghost = self.get_legal_actions(idx + 1)
            if ghost_action not in legal_ghost:
                raise ValueError(
                    f"Illegal action {ghost_action} for ghost {idx + 1}; legal={legal_ghost}"
                )
            new_ghost_positions.append(ghost_action.apply(self.ghosts[idx].pos))

        new_pacman_pos = pacman_action.apply(self.pacman_pos)
        new_steps = self.steps + 1
        new_score = self.score + config.STEP_PENALTY

        # Check collisions (same destination cell or head-on swap)
        colliding_indices: List[int] = []
        for idx, ghost in enumerate(self.ghosts):
            new_g_pos = new_ghost_positions[idx]
            same_cell = new_pacman_pos == new_g_pos
            swapped = (
                new_pacman_pos == ghost.pos and new_g_pos == self.pacman_pos
            )
            if same_cell or swapped:
                colliding_indices.append(idx)

        # Any collision with a non-scared ghost ends the game in a loss
        if any(not self.ghosts[idx].is_scared for idx in colliding_indices):
            updated_ghosts = tuple(
                GhostState(
                    pos=new_ghost_positions[idx],
                    start_pos=ghost.start_pos,
                    scared_timer=max(0, ghost.scared_timer - 1),
                    direction=ghost_actions[idx],
                )
                for idx, ghost in enumerate(self.ghosts)
            )
            return GameState(
                maze=self.maze,
                pacman_pos=new_pacman_pos,
                foods=self.foods,
                capsules=self.capsules,
                ghosts=updated_ghosts,
                score=new_score + config.LOSE_PENALTY,
                steps=new_steps,
                max_steps=self.max_steps,
                won=False,
                lost=True,
                pacman_dir=pacman_action,
            )

        # Handle scared ghost captures
        eaten_indices: Set[int] = set(colliding_indices)
        if eaten_indices:
            new_score += config.SCARED_GHOST_REWARD * len(eaten_indices)

        # Food & capsule consumption
        new_foods = self.foods
        if new_pacman_pos in new_foods:
            new_foods = new_foods - {new_pacman_pos}
            new_score += config.FOOD_REWARD

        new_capsules = self.capsules
        ate_capsule = False
        if new_pacman_pos in new_capsules:
            new_capsules = new_capsules - {new_pacman_pos}
            new_score += config.CAPSULE_REWARD
            ate_capsule = True

        final_ghosts: List[GhostState] = []
        for idx, ghost in enumerate(self.ghosts):
            if idx in eaten_indices:
                final_ghosts.append(
                    GhostState(
                        pos=ghost.start_pos,
                        start_pos=ghost.start_pos,
                        scared_timer=0,
                        direction=Action.STOP,
                    )
                )
            else:
                next_timer = (
                    config.SCARED_DURATION
                    if ate_capsule
                    else max(0, ghost.scared_timer - 1)
                )
                final_ghosts.append(
                    GhostState(
                        pos=new_ghost_positions[idx],
                        start_pos=ghost.start_pos,
                        scared_timer=next_timer,
                        direction=ghost_actions[idx],
                    )
                )

        won = len(new_foods) == 0
        if won:
            new_score += config.WIN_REWARD
        lost = (not won) and (new_steps >= self.max_steps)

        return GameState(
            maze=self.maze,
            pacman_pos=new_pacman_pos,
            foods=new_foods,
            capsules=new_capsules,
            ghosts=tuple(final_ghosts),
            score=new_score,
            steps=new_steps,
            max_steps=self.max_steps,
            won=won,
            lost=lost,
            pacman_dir=pacman_action,
        )

    def _validate_agent_index(self, agent_index: int) -> None:
        if not (0 <= agent_index < self.num_agents):
            raise ValueError(
                f"Invalid agent_index {agent_index}; expected 0..{self.num_agents - 1}."
            )

    def _apply_pacman_move(self, action: Action) -> "GameState":
        new_pos = action.apply(self.pacman_pos)
        new_steps = self.steps + 1
        new_score = self.score + config.STEP_PENALTY

        # Immediate collision with normal ghost
        if any(not g.is_scared and g.pos == new_pos for g in self.ghosts):
            return GameState(
                maze=self.maze,
                pacman_pos=new_pos,
                foods=self.foods,
                capsules=self.capsules,
                ghosts=self.ghosts,
                score=new_score + config.LOSE_PENALTY,
                steps=new_steps,
                max_steps=self.max_steps,
                won=False,
                lost=True,
                pacman_dir=action,
            )

        new_foods = self.foods
        if new_pos in new_foods:
            new_foods = new_foods - {new_pos}
            new_score += config.FOOD_REWARD

        new_capsules = self.capsules
        ate_capsule = False
        if new_pos in new_capsules:
            new_capsules = new_capsules - {new_pos}
            new_score += config.CAPSULE_REWARD
            ate_capsule = True

        updated_ghosts: List[GhostState] = []
        for ghost in self.ghosts:
            if ghost.is_scared and ghost.pos == new_pos:
                new_score += config.SCARED_GHOST_REWARD
                updated_ghosts.append(
                    GhostState(
                        pos=ghost.start_pos,
                        start_pos=ghost.start_pos,
                        scared_timer=0,
                        direction=Action.STOP,
                    )
                )
            elif ate_capsule:
                updated_ghosts.append(
                    GhostState(
                        pos=ghost.pos,
                        start_pos=ghost.start_pos,
                        scared_timer=config.SCARED_DURATION,
                        direction=ghost.direction,
                    )
                )
            else:
                updated_ghosts.append(ghost)

        won = len(new_foods) == 0
        if won:
            new_score += config.WIN_REWARD
        lost = (not won) and (new_steps >= self.max_steps)

        return GameState(
            maze=self.maze,
            pacman_pos=new_pos,
            foods=new_foods,
            capsules=new_capsules,
            ghosts=tuple(updated_ghosts),
            score=new_score,
            steps=new_steps,
            max_steps=self.max_steps,
            won=won,
            lost=lost,
            pacman_dir=action,
        )

    def _apply_ghost_move(self, ghost_idx: int, action: Action) -> "GameState":
        ghost = self.ghosts[ghost_idx]
        new_ghost_pos = action.apply(ghost.pos)
        was_scared = ghost.is_scared
        next_timer = max(0, ghost.scared_timer - 1)
        new_score = self.score
        lost = False

        if new_ghost_pos == self.pacman_pos:
            if was_scared:
                new_score += config.SCARED_GHOST_REWARD
                updated_ghost = GhostState(
                    pos=ghost.start_pos,
                    start_pos=ghost.start_pos,
                    scared_timer=0,
                    direction=Action.STOP,
                )
            else:
                new_score += config.LOSE_PENALTY
                lost = True
                updated_ghost = GhostState(
                    pos=new_ghost_pos,
                    start_pos=ghost.start_pos,
                    scared_timer=0,
                    direction=action,
                )
        else:
            updated_ghost = GhostState(
                pos=new_ghost_pos,
                start_pos=ghost.start_pos,
                scared_timer=next_timer,
                direction=action,
            )

        updated_ghosts = list(self.ghosts)
        updated_ghosts[ghost_idx] = updated_ghost

        return GameState(
            maze=self.maze,
            pacman_pos=self.pacman_pos,
            foods=self.foods,
            capsules=self.capsules,
            ghosts=tuple(updated_ghosts),
            score=new_score,
            steps=self.steps,
            max_steps=self.max_steps,
            won=self.won,
            lost=lost,
            pacman_dir=self.pacman_dir,
        )
