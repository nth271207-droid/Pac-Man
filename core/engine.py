"""Headless game simulation loop for fast deterministic benchmarking and UI stepping."""

import random
import time
from typing import Any, List, Optional, Protocol, Sequence, Tuple, Union

from core.state import GameState
from core.types import Action, AgentMetrics, Position


class PacmanAgentProtocol(Protocol):
    """Structural interface expected from any Pac-Man agent."""

    def get_action(self, state: GameState) -> Tuple[Action, Any]:
        ...


class GhostAgentProtocol(Protocol):
    """Structural interface expected from any Ghost controller."""

    def get_action(
        self, state: GameState, ghost_index: int, rng: random.Random
    ) -> Action:
        ...


class GameEngine:
    """Headless simulation engine coordinating Pac-Man, Ghosts, and telemetry."""

    def __init__(
        self,
        initial_state: GameState,
        pacman_agent: PacmanAgentProtocol,
        ghost_agents: Optional[
            Union[GhostAgentProtocol, Sequence[GhostAgentProtocol]]
        ] = None,
        seed: int = 0,
    ) -> None:
        self.initial_state = initial_state
        self.state = initial_state
        self.pacman_agent = pacman_agent
        self.ghost_agents: List[GhostAgentProtocol] = []
        self.set_ghost_agents(ghost_agents)
        self.seed = seed
        self.rng = random.Random(seed)
        self.metrics = AgentMetrics(seed=seed, score=initial_state.score)
        self.last_telemetry: Any = None
        self.pacman_history: List[Position] = [initial_state.pacman_pos]

    def set_ghost_agents(
        self,
        ghost_agents: Optional[
            Union[GhostAgentProtocol, Sequence[GhostAgentProtocol]]
        ],
    ) -> None:
        """Assign ghost controllers matching the state's ghost count."""
        num_ghosts = self.state.num_ghosts
        if num_ghosts == 0:
            self.ghost_agents = []
            return

        if ghost_agents is None:
            raise ValueError(
                f"Map has {num_ghosts} ghosts, so ghost_agents must be provided."
            )

        if hasattr(ghost_agents, "get_action"):
            self.ghost_agents = [ghost_agents] * num_ghosts  # type: ignore[list-item]
            return

        agents_list = list(ghost_agents)
        if len(agents_list) != num_ghosts:
            raise ValueError(
                f"Expected {num_ghosts} ghost agents, got {len(agents_list)}."
            )
        self.ghost_agents = agents_list

    def reset(self, seed: Optional[int] = None) -> GameState:
        """Reset simulation state, RNG, metrics, and history."""
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.state = self.initial_state.clone()
        self.metrics = AgentMetrics(seed=self.seed, score=self.state.score)
        self.last_telemetry = None
        self.pacman_history = [self.state.pacman_pos]
        return self.state

    def step(self) -> Tuple[GameState, Any]:
        """Execute one full simultaneous turn and update metrics."""
        if self.state.is_terminal():
            return self.state, self.last_telemetry

        t0 = time.perf_counter()
        pacman_action, telemetry = self.pacman_agent.get_action(self.state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ghost_actions = [
            ghost_agent.get_action(self.state, idx + 1, self.rng)
            for idx, ghost_agent in enumerate(self.ghost_agents)
        ]

        self.state = self.state.step(pacman_action, ghost_actions)
        self.last_telemetry = telemetry
        self.pacman_history.append(self.state.pacman_pos)

        nodes_expanded = int(getattr(telemetry, "nodes_expanded", 0) or 0)
        max_frontier = int(getattr(telemetry, "max_frontier", 0) or 0)
        reported_ms = float(getattr(telemetry, "decision_time_ms", 0.0) or 0.0)
        step_time_ms = reported_ms if reported_ms > 0.0 else elapsed_ms

        self.metrics.won = self.state.is_win()
        self.metrics.lost = self.state.is_lose()
        self.metrics.score = self.state.score
        self.metrics.steps = self.state.steps
        self.metrics.last_nodes_expanded = nodes_expanded
        self.metrics.total_nodes_expanded += nodes_expanded
        if max_frontier > self.metrics.max_frontier:
            self.metrics.max_frontier = max_frontier
        self.metrics.last_time_ms = step_time_ms
        self.metrics.total_time_ms += step_time_ms

        return self.state, telemetry

    def run(self, max_steps: Optional[int] = None) -> AgentMetrics:
        """Run the headless simulation until terminal state or max_steps limit."""
        steps_run = 0
        while not self.state.is_terminal():
            if max_steps is not None and steps_run >= max_steps:
                break
            self.step()
            steps_run += 1
        return self.metrics
