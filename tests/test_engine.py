"""Unit tests for Phase 1: maps, Maze, GameState, and headless GameEngine."""

import ast
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Set, Tuple

import pytest

import config
from core import Action, GameEngine, GameState, Maze


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _bfs_reachable(maze: Maze, start: Tuple[int, int]) -> Set[Tuple[int, int]]:
    visited: Set[Tuple[int, int]] = {start}
    queue = deque([start])
    while queue:
        pos = queue.popleft()
        for _, next_pos in maze.get_neighbors(pos):
            if next_pos not in visited:
                visited.add(next_pos)
                queue.append(next_pos)
    return visited


class TestMapsValidation:
    @pytest.mark.parametrize(
        "rel_path,expected_ghosts,min_capsules",
        [
            ("maps/01_small_search.txt", 0, 0),
            ("maps/02_deadend_search.txt", 0, 0),
            ("maps/03_medium_2ghosts.txt", 2, 2),
            ("maps/04_open_arena.txt", 2, 2),
            ("maps/05_classic_4ghosts.txt", 4, 4),
        ],
    )
    def test_builtin_maps_structure_and_connectivity(
        self, rel_path: str, expected_ghosts: int, min_capsules: int
    ) -> None:
        maze = Maze.from_file(PROJECT_ROOT / rel_path)
        assert maze.width >= 3 and maze.height >= 3
        assert len(maze.ghost_starts) == expected_ghosts
        assert len(maze.initial_capsules) >= min_capsules
        assert len(maze.initial_foods) > 0

        # Enclosed perimeter check
        for x in range(maze.width):
            assert maze.walls[0][x] is True
            assert maze.walls[maze.height - 1][x] is True
        for y in range(maze.height):
            assert maze.walls[y][0] is True
            assert maze.walls[y][maze.width - 1] is True

        # Every food, capsule, and ghost start is reachable from Pac-Man start
        reachable = _bfs_reachable(maze, maze.pacman_start)
        assert maze.initial_foods.issubset(reachable)
        assert maze.initial_capsules.issubset(reachable)
        for ghost_pos in maze.ghost_starts:
            assert ghost_pos in reachable

    @pytest.mark.parametrize(
        "bad_map",
        [
            "###\n#P#\n##",  # Non-rectangular
            "###\n P#\n###",  # Open border
            "###\n# #\n###",  # Missing P
            "####\n#PP#\n####",  # Multiple P
            "###\n#X#\n###",  # Invalid char
        ],
    )
    def test_invalid_maps_raise_value_error(self, bad_map: str) -> None:
        with pytest.raises(ValueError):
            Maze.from_string(bad_map)


class TestWallBlockingAndLegalActions:
    def test_walls_block_movement_and_raise_on_illegal(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#####",
                    "#P .#",
                    "#####",
                ]
            )
        )
        state = GameState.from_maze(maze)
        legal = state.get_legal_actions(0)
        assert Action.EAST in legal
        assert Action.STOP in legal
        assert Action.NORTH not in legal
        assert Action.SOUTH not in legal
        assert Action.WEST not in legal

        with pytest.raises(ValueError):
            state.generate_successor(0, Action.NORTH)

        with pytest.raises(ValueError):
            state.step(Action.WEST, [])

    def test_ghost_cannot_stop_unless_boxed_in(self) -> None:
        open_maze = Maze.from_string(
            "\n".join(
                [
                    "#####",
                    "#P G#",
                    "#####",
                ]
            )
        )
        state = GameState.from_maze(open_maze)
        assert state.get_legal_actions(1) == [Action.WEST]

        boxed_maze = Maze.from_string(
            "\n".join(
                [
                    "#####",
                    "#P#G#",
                    "#####",
                ]
            )
        )
        boxed_state = GameState.from_maze(boxed_maze)
        assert boxed_state.get_legal_actions(1) == [Action.STOP]


class TestScoringAndRules:
    def test_food_win_and_step_penalty(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "######",
                    "#P.. #",
                    "######",
                ]
            )
        )
        state = GameState.from_maze(maze)
        s1 = state.generate_successor(0, Action.EAST)
        assert s1.score == config.STEP_PENALTY + config.FOOD_REWARD
        assert not s1.is_terminal()

        s2 = s1.generate_successor(0, Action.EAST)
        expected = 2 * config.STEP_PENALTY + 2 * config.FOOD_REWARD + config.WIN_REWARD
        assert s2.score == expected
        assert s2.is_win() is True
        assert s2.is_lose() is False
        assert s2.is_terminal() is True
        assert s2.get_legal_actions(0) == []

    def test_capsule_scared_timer_and_ghost_capture(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "########",
                    "#Po .G #",
                    "########",
                ]
            )
        )
        state = GameState.from_maze(maze)
        # Eat capsule
        s1 = state.generate_successor(0, Action.EAST)
        assert s1.score == config.STEP_PENALTY + config.CAPSULE_REWARD
        assert s1.ghosts[0].scared_timer == config.SCARED_DURATION
        assert s1.ghosts[0].is_scared is True

        # Countdown scared timer over 30 full ghost moves
        curr = s1
        for remaining in range(config.SCARED_DURATION - 1, -1, -1):
            curr = curr.step(Action.STOP, [Action.EAST if curr.ghosts[0].pos == (5, 1) else Action.WEST])
            assert curr.ghosts[0].scared_timer == remaining
        assert curr.ghosts[0].is_scared is False

        # Test eating scared ghost via generate_successor
        eat_maze = Maze.from_string(
            "\n".join(
                [
                    "#######",
                    "#PoG .#",
                    "#######",
                ]
            )
        )
        st = GameState.from_maze(eat_maze)
        ghost_start = st.ghosts[0].start_pos
        st = st.generate_successor(0, Action.EAST)  # eat capsule at (2, 1)
        assert st.ghosts[0].is_scared
        st = st.generate_successor(0, Action.EAST)  # eat scared ghost at (3, 1)
        assert st.ghosts[0].pos == ghost_start
        assert st.ghosts[0].scared_timer == 0
        assert st.score == (
            2 * config.STEP_PENALTY
            + config.CAPSULE_REWARD
            + config.SCARED_GHOST_REWARD
        )

    def test_timeout_triggers_loss(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#####",
                    "#P .#",
                    "#####",
                ]
            )
        )
        state = GameState.from_maze(maze, max_steps=2)
        s1 = state.generate_successor(0, Action.STOP)
        assert not s1.is_terminal()
        s2 = s1.generate_successor(0, Action.STOP)
        assert s2.steps == 2
        assert s2.is_lose() is True
        assert s2.is_win() is False
        assert s2.is_terminal() is True


class TestSwapCollisions:
    def test_normal_ghost_swap_collision_loses(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "######",
                    "#PG .#",
                    "######",
                ]
            )
        )
        state = GameState.from_maze(maze)
        # Pac-Man at (1,1) -> EAST to (2,1); Ghost at (2,1) -> WEST to (1,1)
        next_state = state.step(Action.EAST, [Action.WEST])
        assert next_state.is_lose() is True
        assert next_state.is_terminal() is True
        assert next_state.score == config.STEP_PENALTY + config.LOSE_PENALTY

    def test_scared_ghost_swap_collision_eats_ghost(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#######",
                    "#PoG .#",
                    "#######",
                ]
            )
        )
        state = GameState.from_maze(maze)
        ghost_start = state.ghosts[0].start_pos
        # Step 1: Pac-Man eats capsule (1,1)->(2,1); Ghost moves (3,1)->(4,1)
        s1 = state.step(Action.EAST, [Action.EAST])
        assert s1.ghosts[0].is_scared
        # Move ghost back adjacent at (3,1) while Pac-Man stays at (2,1)
        s2 = s1.step(Action.STOP, [Action.WEST])
        assert s2.pacman_pos == (2, 1) and s2.ghosts[0].pos == (3, 1)

        # Step 3: Swap! Pac-Man moves EAST (2,1)->(3,1), Ghost moves WEST (3,1)->(2,1)
        s3 = s2.step(Action.EAST, [Action.WEST])
        assert s3.is_lose() is False
        assert s3.ghosts[0].pos == ghost_start
        assert s3.ghosts[0].scared_timer == 0
        assert s3.score == (
            s2.score + config.STEP_PENALTY + config.SCARED_GHOST_REWARD
        )

    def test_following_behind_ghost_same_direction_no_collision(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#######",
                    "#PG  .#",
                    "#######",
                ]
            )
        )
        state = GameState.from_maze(maze)
        # Pac-Man (1,1)->(2,1), Ghost (2,1)->(3,1): no collision
        next_state = state.step(Action.EAST, [Action.EAST])
        assert not next_state.is_terminal()
        assert next_state.pacman_pos == (2, 1)
        assert next_state.ghosts[0].pos == (3, 1)


class TestImmutabilityAndGuardrails:
    def test_original_state_unchanged_and_walls_shared(self) -> None:
        maze = Maze.from_file(PROJECT_ROOT / "maps/03_medium_2ghosts.txt")
        orig = GameState.from_maze(maze)
        orig_foods = orig.foods
        orig_capsules = orig.capsules
        orig_ghosts = orig.ghosts
        orig_pacman = orig.pacman_pos

        cloned = orig.clone()
        assert cloned == orig
        assert cloned.maze is orig.maze
        assert cloned.walls is orig.walls

        legal_p = orig.get_legal_actions(0)[0]
        succ = orig.generate_successor(0, legal_p)
        assert succ.maze is orig.maze
        assert succ.walls is orig.walls
        assert orig.pacman_pos == orig_pacman
        assert orig.foods == orig_foods
        assert orig.capsules == orig_capsules
        assert orig.ghosts == orig_ghosts
        assert orig.score == 0
        assert orig.steps == 0

        ghost_actions = [orig.get_legal_actions(i + 1)[0] for i in range(orig.num_ghosts)]
        stepped = orig.step(legal_p, ghost_actions)
        assert stepped.maze is orig.maze
        assert stepped.walls is orig.walls
        assert orig.steps == 0
        assert orig.score == 0

    def test_no_pygame_in_core_or_config_and_no_deepcopy_in_state(self) -> None:
        files_to_check = [PROJECT_ROOT / "config.py"] + list(
            (PROJECT_ROOT / "core").glob("*.py")
        )
        for py_file in files_to_check:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name != "pygame", f"{py_file} imports pygame"
                        if py_file.name == "state.py":
                            assert alias.name != "copy", "state.py must not import copy"
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "pygame", f"{py_file} imports pygame"
                    if py_file.name == "state.py":
                        assert node.module != "copy", "state.py must not import copy"


@dataclass
class _DummyTelemetry:
    nodes_expanded: int = 3
    max_frontier: int = 5
    decision_time_ms: float = 0.0


class _DeterministicTestPacman:
    def get_action(self, state: GameState):
        legal = [a for a in state.get_legal_actions(0) if a != Action.STOP]
        # Prefer moving toward first remaining food in Manhattan distance
        if state.foods and legal:
            target = min(state.foods)
            best = min(
                legal,
                key=lambda a: abs(a.apply(state.pacman_pos)[0] - target[0])
                + abs(a.apply(state.pacman_pos)[1] - target[1]),
            )
            return best, _DummyTelemetry()
        return Action.STOP, _DummyTelemetry()


class _SeededRandomGhost:
    def get_action(self, state: GameState, ghost_index: int, rng: random.Random) -> Action:
        return rng.choice(state.get_legal_actions(ghost_index))


class TestGameEngineHeadless:
    def test_engine_runs_and_is_deterministic_by_seed(self) -> None:
        state = GameState.from_file(PROJECT_ROOT / "maps/03_medium_2ghosts.txt", max_steps=40)
        engine1 = GameEngine(state, _DeterministicTestPacman(), _SeededRandomGhost(), seed=42)
        metrics1 = engine1.run()

        engine2 = GameEngine(state, _DeterministicTestPacman(), _SeededRandomGhost(), seed=42)
        metrics2 = engine2.run()

        assert metrics1.steps > 0
        assert metrics1.score == metrics2.score
        assert metrics1.steps == metrics2.steps
        assert metrics1.won == metrics2.won
        assert metrics1.lost == metrics2.lost
        assert engine1.pacman_history == engine2.pacman_history
        assert metrics1.total_nodes_expanded == 3 * metrics1.steps
        assert metrics1.max_frontier == 5
        assert metrics1.total_time_ms >= 0.0
