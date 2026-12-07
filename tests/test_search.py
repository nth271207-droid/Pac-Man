"""Unit tests for Phase 2: Search algorithms (BFS, DFS, UCS, A*) and heuristics."""

import ast
from pathlib import Path

import pytest

from agents.heuristics import manhattan_distance, mst_food_heuristic
from agents.search_agents import AStarAgent, BFSAgent, DFSAgent, UCSAgent
from core import GameEngine, GameState, Maze


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestSingleGoalAndNearestSearch:
    @pytest.mark.parametrize(
        "map_rel",
        ["maps/01_small_search.txt", "maps/02_deadend_search.txt"],
    )
    def test_bfs_ucs_astar_same_optimal_cost_and_astar_prunes(self, map_rel: str) -> None:
        state = GameState.from_file(PROJECT_ROOT / map_rel)
        distant_target = max(
            state.foods, key=lambda pos: manhattan_distance(state.pacman_pos, pos)
        )

        bfs = BFSAgent(mode="nearest").plan(state, target=distant_target)
        ucs = UCSAgent(mode="nearest").plan(state, target=distant_target)
        astar = AStarAgent(mode="nearest").plan(state, target=distant_target)
        dfs = DFSAgent(mode="nearest").plan(state, target=distant_target)

        assert bfs.cost > 0
        assert bfs.cost == ucs.cost == astar.cost
        assert dfs.cost >= bfs.cost
        assert astar.nodes_expanded <= bfs.nodes_expanded

        if "02_deadend" in map_rel:
            assert astar.nodes_expanded < bfs.nodes_expanded

        # Verify contiguous path with no wall crossings
        for res in (bfs, dfs, ucs, astar):
            assert res.path[0] == state.pacman_pos
            assert res.path[-1] == distant_target
            assert len(res.actions) == res.cost
            assert len(res.visited_cells) > 0
            for i in range(len(res.path) - 1):
                assert not state.maze.is_wall(res.path[i + 1])
                assert manhattan_distance(res.path[i], res.path[i + 1]) == 1

    @pytest.mark.parametrize("agent_cls", [BFSAgent, DFSAgent, UCSAgent, AStarAgent])
    @pytest.mark.parametrize(
        "map_rel",
        ["maps/01_small_search.txt", "maps/02_deadend_search.txt"],
    )
    def test_all_search_agents_win_headless_episodes(self, agent_cls, map_rel: str) -> None:
        state = GameState.from_file(PROJECT_ROOT / map_rel)
        agent = agent_cls(mode="nearest")
        engine = GameEngine(state, agent)

        # Check telemetry on first step
        _, telemetry = engine.step()
        assert len(telemetry.visited_cells) > 0
        assert len(telemetry.planned_path) >= 2

        metrics = engine.run()
        assert metrics.won is True
        assert metrics.lost is False
        assert engine.state.is_win() is True


class TestMultiFoodAndMSTHeuristic:
    def test_all_food_astar_matches_bfs_optimal_cost_with_fewer_nodes(self) -> None:
        state = GameState.from_file(PROJECT_ROOT / "maps/01_small_search.txt")
        bfs_res = BFSAgent(mode="all_food").plan(state)
        astar_res = AStarAgent(mode="all_food").plan(state)

        assert astar_res.cost > 0
        assert astar_res.cost == bfs_res.cost
        assert astar_res.nodes_expanded < bfs_res.nodes_expanded

        # Run full episode with all_food A* on both search maps
        for map_rel in ("maps/01_small_search.txt", "maps/02_deadend_search.txt"):
            st = GameState.from_file(PROJECT_ROOT / map_rel)
            engine = GameEngine(st, AStarAgent(mode="all_food"))
            metrics = engine.run()
            assert metrics.won is True

    def test_all_food_greedy_fallback_on_large_food_map(self) -> None:
        # Map with >12 foods triggers automatic greedy-replan fallback without blowing up
        maze = Maze.from_string(
            "\n".join(
                [
                    "#################",
                    "#P..............#",
                    "#################",
                ]
            )
        )
        state = GameState.from_maze(maze)
        assert len(state.foods) == 14
        agent = AStarAgent(mode="all_food", max_exact_foods=12)
        metrics = GameEngine(state, agent).run()
        assert metrics.won is True
        assert metrics.steps == 14

    def test_mst_heuristic_edge_cases(self) -> None:
        assert mst_food_heuristic((1, 1), []) == 0
        assert mst_food_heuristic((1, 1), [(4, 5)]) == 7
        assert mst_food_heuristic((1, 1), [(2, 1), (4, 1)]) == 3


class TestAgentsGuardrails:
    def test_no_pygame_imported_in_agents(self) -> None:
        for py_file in (PROJECT_ROOT / "agents").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name != "pygame", f"{py_file} must not import pygame"
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "pygame", f"{py_file} must not import pygame"
