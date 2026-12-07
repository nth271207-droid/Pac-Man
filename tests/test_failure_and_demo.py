"""Unit tests for Phase 6: failure detection and headless demo UI hotkeys."""

import os
from pathlib import Path

import pygame

from core import Action, GameState, Maze
from experiments.failure_logger import detect_dead_end_loss, detect_oscillation
from main import PacManDemoApp


class TestFailureDetection:
    def test_detect_oscillation(self) -> None:
        assert detect_oscillation([(1, 1), (2, 1), (1, 1), (2, 1), (1, 1)], min_bounces=4) is True
        assert detect_oscillation([(1, 1), (2, 1), (1, 1), (2, 1)], min_bounces=4) is False
        assert detect_oscillation([(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)], min_bounces=4) is False
        assert detect_oscillation([(1, 1), (2, 1), (3, 1), (2, 1), (1, 1)], min_bounces=4) is False

    def test_detect_dead_end_loss(self) -> None:
        # Dead-end cell (1, 1) with single exit EAST blocked by ghost
        maze = Maze.from_string(
            "\n".join(
                [
                    "#####",
                    "#PG.#",
                    "#####",
                ]
            )
        )
        state = GameState.from_maze(maze)
        lost_state = state.step(Action.STOP, [Action.WEST])
        assert lost_state.is_lose()
        assert detect_dead_end_loss(lost_state) is True

        # Timeout loss is classified separately from dead-end loss
        timeout_state = GameState.from_maze(maze, max_steps=1).step(
            Action.STOP, [Action.EAST]
        )
        assert timeout_state.is_lose()
        assert detect_dead_end_loss(timeout_state) is False


class TestDemoSmoke:
    def test_demo_app_all_hotkeys_headless(self) -> None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        app = PacManDemoApp(map_index=0, agent_index=3, ghost_mode="chasing", seed=0)
        try:
            app.run_smoke_test()
        finally:
            pygame.quit()
