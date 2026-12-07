"""Core data types, enums, and metrics containers for Pac-Man AI."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

Position = Tuple[int, int]  # (x, y): x=column (east +1), y=row (south +1)


class Action(Enum):
    """Discrete grid movement actions for Pac-Man and Ghosts."""

    NORTH = "NORTH"
    SOUTH = "SOUTH"
    EAST = "EAST"
    WEST = "WEST"
    STOP = "STOP"

    def to_vector(self) -> Tuple[int, int]:
        """Return the (dx, dy) grid delta corresponding to this action."""
        return _ACTION_VECTORS[self]

    def reverse(self) -> "Action":
        """Return the opposite cardinal action, or STOP for STOP."""
        return _REVERSE_ACTIONS[self]

    def apply(self, pos: Position) -> Position:
        """Return the new grid coordinate after applying this action to pos."""
        dx, dy = _ACTION_VECTORS[self]
        return (pos[0] + dx, pos[1] + dy)


_ACTION_VECTORS = {
    Action.NORTH: (0, -1),
    Action.SOUTH: (0, 1),
    Action.EAST: (1, 0),
    Action.WEST: (-1, 0),
    Action.STOP: (0, 0),
}

_REVERSE_ACTIONS = {
    Action.NORTH: Action.SOUTH,
    Action.SOUTH: Action.NORTH,
    Action.EAST: Action.WEST,
    Action.WEST: Action.EAST,
    Action.STOP: Action.STOP,
}

CARDINAL_ACTIONS: Tuple[Action, ...] = (
    Action.NORTH,
    Action.SOUTH,
    Action.EAST,
    Action.WEST,
)

ALL_ACTIONS: Tuple[Action, ...] = (
    Action.NORTH,
    Action.SOUTH,
    Action.EAST,
    Action.WEST,
    Action.STOP,
)


@dataclass(frozen=True, slots=True)
class GhostState:
    """Immutable snapshot of a single ghost's position, timer, and heading."""

    pos: Position
    start_pos: Position
    scared_timer: int = 0
    direction: Action = Action.STOP

    @property
    def is_scared(self) -> bool:
        """Return True while this ghost is in the scared state."""
        return self.scared_timer > 0


@dataclass
class AgentMetrics:
    """Aggregated episode telemetry collected by GameEngine."""

    won: bool = False
    lost: bool = False
    score: int = 0
    steps: int = 0
    total_nodes_expanded: int = 0
    last_nodes_expanded: int = 0
    max_frontier: int = 0
    total_time_ms: float = 0.0
    last_time_ms: float = 0.0
    seed: Optional[int] = None

    @property
    def avg_nodes_per_move(self) -> float:
        """Return average search nodes expanded per Pac-Man move."""
        if self.steps == 0:
            return 0.0
        return self.total_nodes_expanded / self.steps

    @property
    def avg_time_ms(self) -> float:
        """Return average decision latency in milliseconds per Pac-Man move."""
        if self.steps == 0:
            return 0.0
        return self.total_time_ms / self.steps
