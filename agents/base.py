"""Abstract base interfaces and telemetry containers for Pac-Man and Ghost agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import random
from typing import List, Set, Tuple

from core.state import GameState
from core.types import Action


@dataclass
class StepTelemetry:
    """Per-step search/decision telemetry used by the UI overlay and benchmarks."""

    nodes_expanded: int = 0
    max_frontier: int = 0
    decision_time_ms: float = 0.0
    visited_cells: Set[Tuple[int, int]] = field(default_factory=set)
    planned_path: List[Tuple[int, int]] = field(default_factory=list)


class BaseAgent(ABC):
    """Abstract base class for all Pac-Man decision agents."""

    name: str = "BaseAgent"

    @abstractmethod
    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        """Return the next action and telemetry for UI and benchmarking."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset any internal cached plan between episodes."""


class BaseGhost(ABC):
    """Abstract base class for all Ghost controllers."""

    name: str = "BaseGhost"

    @abstractmethod
    def get_action(
        self, state: GameState, ghost_index: int, rng: random.Random
    ) -> Action:
        """Return a legal action for the specified ghost using the provided RNG."""
        raise NotImplementedError
