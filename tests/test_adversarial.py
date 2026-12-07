"""Unit tests for Phase 3: Ghost controllers and Adversarial AI agents."""

import ast
from pathlib import Path
import random

import pytest

from agents.adversarial_agents import (
    AlphaBetaAgent,
    ExpectimaxAgent,
    MinimaxAgent,
    ReflexAgent,
)
from agents.ghosts import ChasingGhost, RandomGhost
from agents.heuristics import manhattan_distance
from core import Action, GameEngine, GameState, Maze


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestGhostControllers:
    def test_random_ghost_legal_non_reverse_and_deterministic(self) -> None:
        state = GameState.from_file(PROJECT_ROOT / "maps/03_medium_2ghosts.txt")
        # Step ghost 1 EAST once so its direction becomes EAST
        s1 = state.generate_successor(1, Action.EAST)
        ghost = RandomGhost()

        rng1 = random.Random(123)
        rng2 = random.Random(123)
        actions1 = [ghost.get_action(s1, 1, rng1) for _ in range(10)]
        actions2 = [ghost.get_action(s1, 1, rng2) for _ in range(10)]
        assert actions1 == actions2

        legal = s1.get_legal_actions(1)
        for act in actions1:
            assert act in legal
            if len(legal) > 1:
                assert act != Action.WEST

    def test_chasing_ghost_chases_when_normal_and_flees_when_scared(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#########",
                    "#P.  G .#",
                    "#########",
                ]
            )
        )
        state = GameState.from_maze(maze)
        ghost = ChasingGhost(chase_prob=1.0, use_bfs=True)
        rng = random.Random(7)

        # Normal ghost at (5,1) chases Pac-Man at (1,1) -> WEST
        assert ghost.get_action(state, 1, rng) == Action.WEST

        # Scared ghost flees Pac-Man -> EAST
        scared_maze = Maze.from_string(
            "\n".join(
                [
                    "#########",
                    "#Po  G .#",
                    "#########",
                ]
            )
        )
        scared_state = GameState.from_maze(scared_maze).generate_successor(0, Action.EAST)
        assert scared_state.ghosts[0].is_scared
        assert ghost.get_action(scared_state, 1, rng) == Action.EAST


class TestAdversarialAgents:
    def test_reflex_avoids_adjacent_ghost_and_eats_food(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#######",
                    "#.P G.#",
                    "#######",
                ]
            )
        )
        state = GameState.from_maze(maze)
        agent = ReflexAgent()
        action, telemetry = agent.get_action(state)
        assert action == Action.WEST
        assert telemetry.nodes_expanded > 0

    def test_alphabeta_matches_minimax_value_with_significantly_fewer_nodes(self) -> None:
        state_map = GameState.from_file(PROJECT_ROOT / "maps/03_medium_2ghosts.txt")
        # Also test a close-quarters multi-ghost state
        close_maze = Maze.from_string(
            "\n".join(
                [
                    "###########",
                    "#o...#...o#",
                    "#..G.P.G..#",
                    "#.........#",
                    "###########",
                ]
            )
        )
        state_close = GameState.from_maze(close_maze)

        for state in (state_map, state_close):
            mm = MinimaxAgent(depth=2)
            ab = AlphaBetaAgent(depth=2)

            mm_action, mm_tel = mm.get_action(state)
            ab_action, ab_tel = ab.get_action(state)

            assert mm_action in state.get_legal_actions(0)
            assert ab_action in state.get_legal_actions(0)
            assert ab.last_value == pytest.approx(mm.last_value)
            assert ab_tel.nodes_expanded < mm_tel.nodes_expanded
            assert len(ab_tel.visited_cells) > 0
            assert len(ab_tel.planned_path) >= 2

    def test_expectimax_returns_safe_legal_action(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#######",
                    "#.PG .#",
                    "#######",
                ]
            )
        )
        state = GameState.from_maze(maze)
        agent = ExpectimaxAgent(depth=2)
        action, telemetry = agent.get_action(state)
        assert action == Action.WEST
        assert telemetry.nodes_expanded > 0

    @pytest.mark.parametrize(
        "agent_factory",
        [
            lambda: ReflexAgent(),
            lambda: MinimaxAgent(depth=2),
            lambda: AlphaBetaAgent(depth=2),
            lambda: ExpectimaxAgent(depth=2),
        ],
    )
    @pytest.mark.parametrize(
        "ghost_factory",
        [
            lambda: RandomGhost(),
            lambda: ChasingGhost(),
        ],
    )
    def test_headless_engine_determinism_all_adversarial_configs(
        self, agent_factory, ghost_factory
    ) -> None:
        state = GameState.from_file(
            PROJECT_ROOT / "maps/03_medium_2ghosts.txt", max_steps=15
        )
        eng1 = GameEngine(state, agent_factory(), ghost_factory(), seed=11)
        m1 = eng1.run()

        eng2 = GameEngine(state, agent_factory(), ghost_factory(), seed=11)
        m2 = eng2.run()

        assert m1.steps == m2.steps == 15 or m1.won or m1.lost
        assert m1.score == m2.score
        assert eng1.pacman_history == eng2.pacman_history
        assert m1.total_nodes_expanded > 0


class TestPhase3Guardrails:
    def test_no_pygame_in_agents(self) -> None:
        for py_file in (PROJECT_ROOT / "agents").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name != "pygame"
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "pygame"
