"""Single-goal and multi-goal graph search agents (BFS, DFS, UCS, A*)."""

from collections import deque
from dataclasses import dataclass
import heapq
import time
from typing import Dict, FrozenSet, List, Optional, Set, Tuple, Union

from agents.base import BaseAgent, StepTelemetry
from agents.heuristics import manhattan_distance, mst_food_heuristic, nearest_food_manhattan
from core.state import GameState
from core.types import Action, Position


@dataclass
class SearchResult:
    """Complete output of a single graph-search planning call."""

    actions: List[Action]
    path: List[Position]
    cost: int
    nodes_expanded: int
    max_frontier: int
    visited_cells: Set[Position]
    time_ms: float


_SearchKey = Union[Position, Tuple[Position, FrozenSet[Position]]]


class _BaseSearchAgent(BaseAgent):
    """Shared planning & caching infrastructure for deterministic search agents."""

    algorithm_key: str = "base"

    def __init__(self, mode: str = "nearest", max_exact_foods: int = 12) -> None:
        if mode not in ("nearest", "all_food"):
            raise ValueError(f"Unsupported search mode {mode!r}; expected 'nearest' or 'all_food'.")
        self.mode = mode
        self.max_exact_foods = max_exact_foods
        self._cached_actions: List[Action] = []
        self._cached_path: List[Position] = []
        self._last_visited: Set[Position] = set()

    def reset(self) -> None:
        """Clear cached path and actions."""
        self._cached_actions.clear()
        self._cached_path.clear()
        self._last_visited.clear()

    def get_action(self, state: GameState) -> Tuple[Action, StepTelemetry]:
        """Return next planned action, replanning when cache is empty or invalidated."""
        if state.is_terminal() or not state.foods:
            self.reset()
            return Action.STOP, StepTelemetry()

        # Check if cached path still matches current position and hasn't drifted
        if self._cached_actions and self._cached_path:
            if self._cached_path[0] == state.pacman_pos:
                next_action = self._cached_actions.pop(0)
                self._cached_path.pop(0)
                telemetry = StepTelemetry(
                    nodes_expanded=0,
                    max_frontier=0,
                    decision_time_ms=0.0,
                    visited_cells=set(self._last_visited),
                    planned_path=list(self._cached_path),
                )
                return next_action, telemetry

        result = self.plan(state)
        if not result.actions:
            self.reset()
            return Action.STOP, StepTelemetry(
                nodes_expanded=result.nodes_expanded,
                max_frontier=result.max_frontier,
                decision_time_ms=result.time_ms,
                visited_cells=result.visited_cells,
                planned_path=[],
            )

        self._last_visited = set(result.visited_cells)
        self._cached_actions = list(result.actions[1:])
        # result.path includes start position at index 0; remaining path starts after first step
        self._cached_path = list(result.path[1:])

        telemetry = StepTelemetry(
            nodes_expanded=result.nodes_expanded,
            max_frontier=result.max_frontier,
            decision_time_ms=result.time_ms,
            visited_cells=set(result.visited_cells),
            planned_path=list(result.path),
        )
        return result.actions[0], telemetry

    def plan(self, state: GameState, target: Optional[Position] = None) -> SearchResult:
        """Plan an action sequence from state.pacman_pos to target or remaining foods."""
        start_time = time.perf_counter()
        use_all_food = (
            target is None
            and self.mode == "all_food"
            and len(state.foods) <= self.max_exact_foods
        )

        if target is not None:
            goals: FrozenSet[Position] = frozenset({target})
        else:
            goals = state.foods

        if not goals:
            return SearchResult([], [state.pacman_pos], 0, 0, 0, set(), 0.0)

        if use_all_food:
            result = self._search_all_food(state)
        else:
            result = self._search_nearest(state, goals, target)

        result.time_ms = (time.perf_counter() - start_time) * 1000.0
        return result

    def _heuristic_nearest(
        self, pos: Position, goals: FrozenSet[Position], target: Optional[Position]
    ) -> int:
        if target is not None:
            return manhattan_distance(pos, target)
        return nearest_food_manhattan(pos, goals)

    def _reconstruct(
        self,
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]],
        goal_key: _SearchKey,
    ) -> Tuple[List[Action], List[Position]]:
        actions: List[Action] = []
        positions: List[Position] = []
        curr: Optional[_SearchKey] = goal_key

        while curr is not None:
            pos = curr[0] if isinstance(curr[0], tuple) else curr  # type: ignore[assignment]
            positions.append(pos)  # type: ignore[arg-type]
            prev = parent[curr]
            if prev is None:
                break
            prev_key, action = prev
            actions.append(action)
            curr = prev_key

        actions.reverse()
        positions.reverse()
        return actions, positions

    def _search_nearest(
        self, state: GameState, goals: FrozenSet[Position], target: Optional[Position]
    ) -> SearchResult:
        raise NotImplementedError

    def _search_all_food(self, state: GameState) -> SearchResult:
        raise NotImplementedError


class BFSAgent(_BaseSearchAgent):
    """Breadth-First Search agent (optimal on unweighted grids)."""

    name = "BFS"
    algorithm_key = "bfs"

    def _search_nearest(
        self, state: GameState, goals: FrozenSet[Position], target: Optional[Position]
    ) -> SearchResult:
        start = state.pacman_pos
        queue = deque([start])
        seen: Set[Position] = {start}
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start: None}
        visited_cells: Set[Position] = set()
        nodes_expanded = 0
        max_frontier = 1

        while queue:
            max_frontier = max(max_frontier, len(queue))
            curr = queue.popleft()
            visited_cells.add(curr)

            if curr in goals:
                actions, path = self._reconstruct(parent, curr)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, visited_cells, 0.0
                )

            nodes_expanded += 1
            for action, nxt in state.maze.get_neighbors(curr):
                if nxt not in seen:
                    seen.add(nxt)
                    parent[nxt] = (curr, action)
                    queue.append(nxt)

        return SearchResult([], [start], 0, nodes_expanded, max_frontier, visited_cells, 0.0)

    def _search_all_food(self, state: GameState) -> SearchResult:
        start_key = (state.pacman_pos, state.foods)
        queue = deque([start_key])
        seen: Set[Tuple[Position, FrozenSet[Position]]] = {start_key}
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start_key: None}
        visited_cells: Set[Position] = set()
        nodes_expanded = 0
        max_frontier = 1

        while queue:
            max_frontier = max(max_frontier, len(queue))
            curr_key = queue.popleft()
            pos, remaining = curr_key
            visited_cells.add(pos)

            if not remaining:
                actions, path = self._reconstruct(parent, curr_key)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, visited_cells, 0.0
                )

            nodes_expanded += 1
            for action, nxt in state.maze.get_neighbors(pos):
                nxt_remaining = remaining - {nxt} if nxt in remaining else remaining
                nxt_key = (nxt, nxt_remaining)
                if nxt_key not in seen:
                    seen.add(nxt_key)
                    parent[nxt_key] = (curr_key, action)
                    queue.append(nxt_key)

        return SearchResult([], [state.pacman_pos], 0, nodes_expanded, max_frontier, visited_cells, 0.0)


class DFSAgent(_BaseSearchAgent):
    """Iterative Depth-First Search agent."""

    name = "DFS"
    algorithm_key = "dfs"

    def _search_nearest(
        self, state: GameState, goals: FrozenSet[Position], target: Optional[Position]
    ) -> SearchResult:
        start = state.pacman_pos
        stack: List[Position] = [start]
        visited: Set[Position] = set()
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start: None}
        nodes_expanded = 0
        max_frontier = 1

        while stack:
            max_frontier = max(max_frontier, len(stack))
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)

            if curr in goals:
                actions, path = self._reconstruct(parent, curr)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, visited, 0.0
                )

            nodes_expanded += 1
            for action, nxt in reversed(state.maze.get_neighbors(curr)):
                if nxt not in visited:
                    if nxt not in parent:
                        parent[nxt] = (curr, action)
                    else:
                        parent[nxt] = (curr, action)
                    stack.append(nxt)

        return SearchResult([], [start], 0, nodes_expanded, max_frontier, visited, 0.0)

    def _search_all_food(self, state: GameState) -> SearchResult:
        start_key = (state.pacman_pos, state.foods)
        stack: List[Tuple[Position, FrozenSet[Position]]] = [start_key]
        visited: Set[Tuple[Position, FrozenSet[Position]]] = set()
        visited_cells: Set[Position] = set()
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start_key: None}
        nodes_expanded = 0
        max_frontier = 1

        while stack:
            max_frontier = max(max_frontier, len(stack))
            curr_key = stack.pop()
            if curr_key in visited:
                continue
            visited.add(curr_key)
            pos, remaining = curr_key
            visited_cells.add(pos)

            if not remaining:
                actions, path = self._reconstruct(parent, curr_key)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, visited_cells, 0.0
                )

            nodes_expanded += 1
            for action, nxt in reversed(state.maze.get_neighbors(pos)):
                nxt_remaining = remaining - {nxt} if nxt in remaining else remaining
                nxt_key = (nxt, nxt_remaining)
                if nxt_key not in visited:
                    parent[nxt_key] = (curr_key, action)
                    stack.append(nxt_key)

        return SearchResult([], [state.pacman_pos], 0, nodes_expanded, max_frontier, visited_cells, 0.0)


class UCSAgent(_BaseSearchAgent):
    """Uniform Cost Search (Dijkstra) agent with unit step cost."""

    name = "UCS"
    algorithm_key = "ucs"

    def _search_nearest(
        self, state: GameState, goals: FrozenSet[Position], target: Optional[Position]
    ) -> SearchResult:
        start = state.pacman_pos
        counter = 0
        heap: List[Tuple[int, int, Position]] = [(0, counter, start)]
        best_g: Dict[Position, int] = {start: 0}
        closed: Set[Position] = set()
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start: None}
        nodes_expanded = 0
        max_frontier = 1

        while heap:
            max_frontier = max(max_frontier, len(heap))
            g, _, curr = heapq.heappop(heap)
            if curr in closed:
                continue
            closed.add(curr)

            if curr in goals:
                actions, path = self._reconstruct(parent, curr)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, closed, 0.0
                )

            nodes_expanded += 1
            for action, nxt in state.maze.get_neighbors(curr):
                new_g = g + 1
                if nxt not in closed and new_g < best_g.get(nxt, 10**9):
                    best_g[nxt] = new_g
                    parent[nxt] = (curr, action)
                    counter += 1
                    heapq.heappush(heap, (new_g, counter, nxt))

        return SearchResult([], [start], 0, nodes_expanded, max_frontier, closed, 0.0)

    def _search_all_food(self, state: GameState) -> SearchResult:
        start_key = (state.pacman_pos, state.foods)
        counter = 0
        heap: List[Tuple[int, int, Tuple[Position, FrozenSet[Position]]]] = [
            (0, counter, start_key)
        ]
        best_g: Dict[Tuple[Position, FrozenSet[Position]], int] = {start_key: 0}
        closed: Set[Tuple[Position, FrozenSet[Position]]] = set()
        visited_cells: Set[Position] = set()
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start_key: None}
        nodes_expanded = 0
        max_frontier = 1

        while heap:
            max_frontier = max(max_frontier, len(heap))
            g, _, curr_key = heapq.heappop(heap)
            if curr_key in closed:
                continue
            closed.add(curr_key)
            pos, remaining = curr_key
            visited_cells.add(pos)

            if not remaining:
                actions, path = self._reconstruct(parent, curr_key)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, visited_cells, 0.0
                )

            nodes_expanded += 1
            for action, nxt in state.maze.get_neighbors(pos):
                nxt_remaining = remaining - {nxt} if nxt in remaining else remaining
                nxt_key = (nxt, nxt_remaining)
                new_g = g + 1
                if nxt_key not in closed and new_g < best_g.get(nxt_key, 10**9):
                    best_g[nxt_key] = new_g
                    parent[nxt_key] = (curr_key, action)
                    counter += 1
                    heapq.heappush(heap, (new_g, counter, nxt_key))

        return SearchResult([], [state.pacman_pos], 0, nodes_expanded, max_frontier, visited_cells, 0.0)


class AStarAgent(_BaseSearchAgent):
    """A* Search agent using Manhattan (single-goal) and MST (multi-goal) heuristics."""

    name = "A*"
    algorithm_key = "astar"

    def _search_nearest(
        self, state: GameState, goals: FrozenSet[Position], target: Optional[Position]
    ) -> SearchResult:
        start = state.pacman_pos
        h0 = self._heuristic_nearest(start, goals, target)
        counter = 0
        heap: List[Tuple[int, int, int, Position]] = [(h0, h0, counter, start)]
        best_g: Dict[Position, int] = {start: 0}
        closed: Set[Position] = set()
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start: None}
        nodes_expanded = 0
        max_frontier = 1

        while heap:
            max_frontier = max(max_frontier, len(heap))
            f, _, _, curr = heapq.heappop(heap)
            if curr in closed:
                continue
            closed.add(curr)

            if curr in goals:
                actions, path = self._reconstruct(parent, curr)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, closed, 0.0
                )

            g = best_g[curr]
            nodes_expanded += 1
            for action, nxt in state.maze.get_neighbors(curr):
                new_g = g + 1
                if nxt not in closed and new_g < best_g.get(nxt, 10**9):
                    best_g[nxt] = new_g
                    parent[nxt] = (curr, action)
                    h = self._heuristic_nearest(nxt, goals, target)
                    counter += 1
                    heapq.heappush(heap, (new_g + h, h, counter, nxt))

        return SearchResult([], [start], 0, nodes_expanded, max_frontier, closed, 0.0)

    def _search_all_food(self, state: GameState) -> SearchResult:
        start_key = (state.pacman_pos, state.foods)
        h0 = mst_food_heuristic(state.pacman_pos, state.foods)
        counter = 0
        heap: List[Tuple[int, int, int, Tuple[Position, FrozenSet[Position]]]] = [
            (h0, h0, counter, start_key)
        ]
        best_g: Dict[Tuple[Position, FrozenSet[Position]], int] = {start_key: 0}
        closed: Set[Tuple[Position, FrozenSet[Position]]] = set()
        visited_cells: Set[Position] = set()
        parent: Dict[_SearchKey, Optional[Tuple[_SearchKey, Action]]] = {start_key: None}
        nodes_expanded = 0
        max_frontier = 1

        while heap:
            max_frontier = max(max_frontier, len(heap))
            _, _, _, curr_key = heapq.heappop(heap)
            if curr_key in closed:
                continue
            closed.add(curr_key)
            pos, remaining = curr_key
            visited_cells.add(pos)

            if not remaining:
                actions, path = self._reconstruct(parent, curr_key)
                return SearchResult(
                    actions, path, len(actions), nodes_expanded, max_frontier, visited_cells, 0.0
                )

            g = best_g[curr_key]
            nodes_expanded += 1
            for action, nxt in state.maze.get_neighbors(pos):
                nxt_remaining = remaining - {nxt} if nxt in remaining else remaining
                nxt_key = (nxt, nxt_remaining)
                new_g = g + 1
                if nxt_key not in closed and new_g < best_g.get(nxt_key, 10**9):
                    best_g[nxt_key] = new_g
                    parent[nxt_key] = (curr_key, action)
                    h = mst_food_heuristic(nxt, nxt_remaining)
                    counter += 1
                    heapq.heappush(heap, (new_g + h, h, counter, nxt_key))

        return SearchResult([], [state.pacman_pos], 0, nodes_expanded, max_frontier, visited_cells, 0.0)
