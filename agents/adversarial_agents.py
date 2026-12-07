"""Adversarial Pac-Man agents: Reflex, Minimax, Alpha-Beta, and Expectimax."""

from dataclasses import dataclass, field
import time
from typing import Callable, List, Set, Tuple

from agents.base import BaseAgent, StepTelemetry
from agents.heuristics import evaluation_function
from core.state import GameState
from core.types import Action, Position


@dataclass
class _SearchStats:
    nodes_expanded: int = 0
    max_depth_seen: int = 0
    visited_cells: Set[Position] = field(default_factory=set)


class ReflexAgent(BaseAgent):
    """Depth-1 greedy reflex agent evaluating immediate Pac-Man successors."""

    name = "Reflex"
    algorithm_key = "reflex"

    def __init__(
        self, eval_fn: Callable[[GameState], float] = evaluation_function
    ) -> None:
        self.eval_fn = eval_fn
        self.last_value: float = 0.0

    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        if state.is_terminal():
            return Action.STOP, StepTelemetry()

        t0 = time.perf_counter()
        legal = state.get_legal_actions(0)
        best_action = legal[0]
        best_value = float("-inf")
        visited_cells: Set[Position] = {state.pacman_pos}

        for action in legal:
            succ = state.generate_successor(0, action)
            visited_cells.add(succ.pacman_pos)
            value = self.eval_fn(succ)
            if value > best_value:
                best_value = value
                best_action = action

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_value = best_value
        planned_path = [state.pacman_pos, best_action.apply(state.pacman_pos)]
        return best_action, StepTelemetry(
            nodes_expanded=len(legal),
            max_frontier=len(legal),
            decision_time_ms=elapsed_ms,
            visited_cells=visited_cells,
            planned_path=planned_path,
        )


class MinimaxAgent(BaseAgent):
    """Multi-agent Minimax search over Pac-Man (Max) and Ghosts (Min)."""

    name = "Minimax"
    algorithm_key = "minimax"

    def __init__(
        self,
        depth: int = 2,
        eval_fn: Callable[[GameState], float] = evaluation_function,
    ) -> None:
        self.depth = max(1, depth)
        self.eval_fn = eval_fn
        self.last_value: float = 0.0

    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        if state.is_terminal():
            return Action.STOP, StepTelemetry()

        t0 = time.perf_counter()
        stats = _SearchStats(visited_cells={state.pacman_pos})
        legal = state.get_legal_actions(0)
        best_action = legal[0]
        best_value = float("-inf")
        best_pv: List[Position] = [state.pacman_pos]

        next_agent = 1 if state.num_ghosts > 0 else 0
        next_depth = self.depth - 1 if next_agent == 0 else self.depth

        for action in legal:
            succ = state.generate_successor(0, action)
            stats.nodes_expanded += 1
            stats.visited_cells.add(succ.pacman_pos)
            val, pv = self._minimax(succ, next_agent, next_depth, 1, stats)
            if val > best_value:
                best_value = val
                best_action = action
                best_pv = [state.pacman_pos] + pv

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_value = best_value
        return best_action, StepTelemetry(
            nodes_expanded=stats.nodes_expanded,
            max_frontier=stats.max_depth_seen,
            decision_time_ms=elapsed_ms,
            visited_cells=stats.visited_cells,
            planned_path=best_pv,
        )

    def _minimax(
        self,
        state: GameState,
        agent_index: int,
        remaining_depth: int,
        ply: int,
        stats: _SearchStats,
    ) -> Tuple[float, List[Position]]:
        if ply > stats.max_depth_seen:
            stats.max_depth_seen = ply

        if remaining_depth == 0 or state.is_terminal():
            return self.eval_fn(state), [state.pacman_pos]

        legal = state.get_legal_actions(agent_index)
        next_agent = (agent_index + 1) % state.num_agents
        next_depth = remaining_depth - 1 if next_agent == 0 else remaining_depth

        if agent_index == 0:
            best_val = float("-inf")
            best_pv: List[Position] = [state.pacman_pos]
            for action in legal:
                succ = state.generate_successor(0, action)
                stats.nodes_expanded += 1
                stats.visited_cells.add(succ.pacman_pos)
                val, child_pv = self._minimax(succ, next_agent, next_depth, ply + 1, stats)
                if val > best_val:
                    best_val = val
                    best_pv = [state.pacman_pos] + child_pv
            return best_val, best_pv

        best_val = float("inf")
        best_pv = [state.pacman_pos]
        for action in legal:
            succ = state.generate_successor(agent_index, action)
            stats.nodes_expanded += 1
            val, child_pv = self._minimax(succ, next_agent, next_depth, ply + 1, stats)
            if val < best_val:
                best_val = val
                best_pv = child_pv
        return best_val, best_pv


class AlphaBetaAgent(BaseAgent):
    """Multi-agent Minimax with Alpha-Beta pruning (exact Minimax equivalence)."""

    name = "Alpha-Beta"
    algorithm_key = "alphabeta"

    def __init__(
        self,
        depth: int = 2,
        eval_fn: Callable[[GameState], float] = evaluation_function,
    ) -> None:
        self.depth = max(1, depth)
        self.eval_fn = eval_fn
        self.last_value: float = 0.0

    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        if state.is_terminal():
            return Action.STOP, StepTelemetry()

        t0 = time.perf_counter()
        stats = _SearchStats(visited_cells={state.pacman_pos})
        legal = state.get_legal_actions(0)
        best_action = legal[0]
        best_value = float("-inf")
        alpha = float("-inf")
        beta = float("inf")
        best_pv: List[Position] = [state.pacman_pos]

        next_agent = 1 if state.num_ghosts > 0 else 0
        next_depth = self.depth - 1 if next_agent == 0 else self.depth

        for action in legal:
            succ = state.generate_successor(0, action)
            stats.nodes_expanded += 1
            stats.visited_cells.add(succ.pacman_pos)
            val, pv = self._alphabeta(
                succ, next_agent, next_depth, alpha, beta, 1, stats
            )
            if val > best_value:
                best_value = val
                best_action = action
                best_pv = [state.pacman_pos] + pv
            if best_value > alpha:
                alpha = best_value

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_value = best_value
        return best_action, StepTelemetry(
            nodes_expanded=stats.nodes_expanded,
            max_frontier=stats.max_depth_seen,
            decision_time_ms=elapsed_ms,
            visited_cells=stats.visited_cells,
            planned_path=best_pv,
        )

    def _alphabeta(
        self,
        state: GameState,
        agent_index: int,
        remaining_depth: int,
        alpha: float,
        beta: float,
        ply: int,
        stats: _SearchStats,
    ) -> Tuple[float, List[Position]]:
        if ply > stats.max_depth_seen:
            stats.max_depth_seen = ply

        if remaining_depth == 0 or state.is_terminal():
            return self.eval_fn(state), [state.pacman_pos]

        legal = state.get_legal_actions(agent_index)
        next_agent = (agent_index + 1) % state.num_agents
        next_depth = remaining_depth - 1 if next_agent == 0 else remaining_depth

        if agent_index == 0:
            v = float("-inf")
            best_pv: List[Position] = [state.pacman_pos]
            for action in legal:
                succ = state.generate_successor(0, action)
                stats.nodes_expanded += 1
                stats.visited_cells.add(succ.pacman_pos)
                val, child_pv = self._alphabeta(
                    succ, next_agent, next_depth, alpha, beta, ply + 1, stats
                )
                if val > v:
                    v = val
                    best_pv = [state.pacman_pos] + child_pv
                if v > beta:
                    return v, best_pv
                if v > alpha:
                    alpha = v
            return v, best_pv

        v = float("inf")
        best_pv = [state.pacman_pos]
        for action in legal:
            succ = state.generate_successor(agent_index, action)
            stats.nodes_expanded += 1
            val, child_pv = self._alphabeta(
                succ, next_agent, next_depth, alpha, beta, ply + 1, stats
            )
            if val < v:
                v = val
                best_pv = child_pv
            if v < alpha:
                return v, best_pv
            if v < beta:
                beta = v
        return v, best_pv


class ExpectimaxAgent(BaseAgent):
    """Multi-agent Expectimax assuming uniform chance transitions for Ghosts."""

    name = "Expectimax"
    algorithm_key = "expectimax"

    def __init__(
        self,
        depth: int = 2,
        eval_fn: Callable[[GameState], float] = evaluation_function,
    ) -> None:
        self.depth = max(1, depth)
        self.eval_fn = eval_fn
        self.last_value: float = 0.0

    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        if state.is_terminal():
            return Action.STOP, StepTelemetry()

        t0 = time.perf_counter()
        stats = _SearchStats(visited_cells={state.pacman_pos})
        legal = state.get_legal_actions(0)
        best_action = legal[0]
        best_value = float("-inf")
        best_pv: List[Position] = [state.pacman_pos]

        next_agent = 1 if state.num_ghosts > 0 else 0
        next_depth = self.depth - 1 if next_agent == 0 else self.depth

        for action in legal:
            succ = state.generate_successor(0, action)
            stats.nodes_expanded += 1
            stats.visited_cells.add(succ.pacman_pos)
            val, pv = self._expectimax(succ, next_agent, next_depth, 1, stats)
            if val > best_value:
                best_value = val
                best_action = action
                best_pv = [state.pacman_pos] + pv

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_value = best_value
        return best_action, StepTelemetry(
            nodes_expanded=stats.nodes_expanded,
            max_frontier=stats.max_depth_seen,
            decision_time_ms=elapsed_ms,
            visited_cells=stats.visited_cells,
            planned_path=best_pv,
        )

    def _expectimax(
        self,
        state: GameState,
        agent_index: int,
        remaining_depth: int,
        ply: int,
        stats: _SearchStats,
    ) -> Tuple[float, List[Position]]:
        if ply > stats.max_depth_seen:
            stats.max_depth_seen = ply

        if remaining_depth == 0 or state.is_terminal():
            return self.eval_fn(state), [state.pacman_pos]

        legal = state.get_legal_actions(agent_index)
        next_agent = (agent_index + 1) % state.num_agents
        next_depth = remaining_depth - 1 if next_agent == 0 else remaining_depth

        if agent_index == 0:
            best_val = float("-inf")
            best_pv: List[Position] = [state.pacman_pos]
            for action in legal:
                succ = state.generate_successor(0, action)
                stats.nodes_expanded += 1
                stats.visited_cells.add(succ.pacman_pos)
                val, child_pv = self._expectimax(
                    succ, next_agent, next_depth, ply + 1, stats
                )
                if val > best_val:
                    best_val = val
                    best_pv = [state.pacman_pos] + child_pv
            return best_val, best_pv

        total_val = 0.0
        sample_pv: List[Position] = [state.pacman_pos]
        for idx, action in enumerate(legal):
            succ = state.generate_successor(agent_index, action)
            stats.nodes_expanded += 1
            val, child_pv = self._expectimax(
                succ, next_agent, next_depth, ply + 1, stats
            )
            total_val += val
            if idx == 0:
                sample_pv = child_pv
        return total_val / len(legal), sample_pv
