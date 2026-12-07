"""Unit tests for Phase 3: Ghost controllers and Adversarial AI agents."""

import ast
from pathlib import Path
import random

import pytest

import config
from agents.adversarial_agents import (
    AlphaBetaAgent,
    ExpectimaxAgent,
    MinimaxAgent,
    ReflexAgent,
)
from agents.ghosts import (
    BlinkyGhost,
    ChasingGhost,
    ClassicGhostTeam,
    ClydeGhost,
    InkyGhost,
    PinkyGhost,
    RandomGhost,
)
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


class TestClassicGhosts:
    def test_default_speed_is_half_second_per_tile(self) -> None:
        assert config.DEFAULT_FPS == 2
        assert config.TILE_STEP_SECONDS == pytest.approx(0.5)

    def test_blinky_chase_scatter_and_angry_mode(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#############",
                    "#P.........G#",
                    "#...........#",
                    "#############",
                ]
            )
        )
        state = GameState.from_maze(maze)
        blinky = BlinkyGhost(angry_dot_threshold=5)

        # At step 0 (Scatter wave), >5 dots -> targets upper-right scatter corner (11, 1)
        assert blinky.is_angry(state) is False
        assert blinky.scatter_corner(state) == (11, 1)
        assert blinky.get_target_tile(state, 1) == (11, 1)

        # At step 10 (Chase wave) -> chases Pac-Man directly
        chase_state = GameState(
            maze=state.maze,
            pacman_pos=state.pacman_pos,
            foods=state.foods,
            capsules=state.capsules,
            ghosts=state.ghosts,
            steps=config.CLASSIC_SCATTER_STEPS,
        )
        assert blinky.get_target_tile(chase_state, 1) == state.pacman_pos

        # Angry mode overrides Scatter when remaining dots <= threshold
        few_foods = frozenset(list(state.foods)[:5])
        angry_state = GameState(
            maze=state.maze,
            pacman_pos=state.pacman_pos,
            foods=few_foods,
            capsules=state.capsules,
            ghosts=state.ghosts,
            steps=0,
        )
        assert blinky.is_angry(angry_state) is True
        assert blinky.get_target_tile(angry_state, 1) == angry_state.pacman_pos

    def test_pinky_4_ahead_and_up_bug(self) -> None:
        state = GameState.from_file(PROJECT_ROOT / "maps/05_classic_4ghosts.txt")
        pinky = PinkyGhost()
        assert pinky.scatter_corner(state) == (1, 1)

        px, py = state.pacman_pos
        east_state = GameState(
            maze=state.maze,
            pacman_pos=(px, py),
            foods=state.foods,
            capsules=state.capsules,
            ghosts=state.ghosts,
            steps=config.CLASSIC_SCATTER_STEPS,
            pacman_dir=Action.EAST,
        )
        assert pinky.chase_target(east_state, 2) == (px + 4, py)

        # Classic UP overflow bug: 4 up AND 4 left
        north_state = GameState(
            maze=state.maze,
            pacman_pos=(px, py),
            foods=state.foods,
            capsules=state.capsules,
            ghosts=state.ghosts,
            steps=config.CLASSIC_SCATTER_STEPS,
            pacman_dir=Action.NORTH,
        )
        assert pinky.chase_target(north_state, 2) == (px - 4, py - 4)

    def test_inky_doubled_vector_from_blinky(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#############",
                    "#..G..P....G#",
                    "#...........#",
                    "#..........G#",
                    "#############",
                ]
            )
        )
        state = GameState.from_maze(maze)
        inky = InkyGhost()
        assert inky.scatter_corner(state) == (11, 3)

        # Pac-Man at (6, 1) facing EAST -> pivot = (8, 1); Blinky at (3, 1) -> (13, 1)
        east_state = GameState(
            maze=state.maze,
            pacman_pos=(6, 1),
            foods=state.foods,
            capsules=state.capsules,
            ghosts=state.ghosts,
            steps=config.CLASSIC_SCATTER_STEPS,
            pacman_dir=Action.EAST,
        )
        assert inky.chase_target(east_state, 3) == (13, 1)

    def test_clyde_8_tile_radius_and_classic_team_determinism(self) -> None:
        maze = Maze.from_string(
            "\n".join(
                [
                    "#####################",
                    "#P.................G#",
                    "#...................#",
                    "#####################",
                ]
            )
        )
        state = GameState.from_maze(maze)
        clyde = ClydeGhost()
        assert clyde.scatter_corner(state) == (1, 2)

        # Distance between (1,1) and (19,1) is 18 > 8 -> chase Pac-Man
        assert clyde.chase_target(state, 1) == (1, 1)

        # Distance between (1,1) and (5,1) is 4 <= 8 -> scatter corner
        close_ghost = state.ghosts[0].__class__(pos=(5, 1), start_pos=(19, 1))
        close_state = GameState(
            maze=state.maze,
            pacman_pos=(1, 1),
            foods=state.foods,
            capsules=state.capsules,
            ghosts=(close_ghost,),
            steps=config.CLASSIC_SCATTER_STEPS,
        )
        assert clyde.chase_target(close_state, 1) == clyde.scatter_corner(close_state)

        # ClassicGhostTeam runs deterministically on 05_classic_4ghosts.txt
        classic_state = GameState.from_file(
            PROJECT_ROOT / "maps/05_classic_4ghosts.txt", max_steps=15
        )
        eng1 = GameEngine(classic_state, AlphaBetaAgent(depth=1), ClassicGhostTeam(), seed=5)
        eng2 = GameEngine(classic_state, AlphaBetaAgent(depth=1), ClassicGhostTeam(), seed=5)
        m1 = eng1.run()
        m2 = eng2.run()
        assert m1.score == m2.score
        assert eng1.pacman_history == eng2.pacman_history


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
