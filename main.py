"""Interactive Pygame demo entry point for Pac-Man AI."""

import argparse
from pathlib import Path
from typing import List, Optional, Set, Tuple

import pygame

import config
from agents.base import BaseGhost
from agents.ghosts import ChasingGhost, ClassicGhostTeam, RandomGhost
from core.engine import GameEngine
from core.state import GameState
from core.types import Position
from ui.dashboard import AGENT_SPECS, Dashboard, handle_keydown
from ui.renderer import MazeRenderer


PROJECT_ROOT = Path(__file__).resolve().parent
GHOST_MODES: Tuple[str, ...] = ("classic", "chasing", "random")


class PacManDemoApp:
    """Coordinates Pygame windowing, controls, simulation engine, and rendering."""

    MIN_WINDOW_HEIGHT = 480

    def __init__(
        self,
        map_index: int = 4,
        agent_index: int = 6,
        ghost_mode: str = "classic",
        seed: int = 0,
        fps: int = config.DEFAULT_FPS,
    ) -> None:
        self.map_paths: List[Path] = [PROJECT_ROOT / rel for rel in config.MAP_FILES]
        self.map_index = map_index % len(self.map_paths)
        self.agent_index = agent_index % len(AGENT_SPECS)
        self.ghost_mode = ghost_mode if ghost_mode in GHOST_MODES else "classic"
        self.seed = seed
        self.fps = max(config.MIN_FPS, min(config.MAX_FPS, fps))
        self.paused = False
        self.show_overlay = True
        self.running = True

        pygame.init()
        pygame.display.set_caption("Pac-Man AI — Interactive Demo")

        self.renderer = MazeRenderer(tile_size=config.TILE_SIZE)
        self.dashboard = Dashboard(width=config.DASHBOARD_WIDTH)
        self.clock = pygame.time.Clock()
        self.screen: pygame.Surface
        self.engine: GameEngine
        self.prev_state: GameState
        self._ghost_controller: Optional[BaseGhost] = None
        self._step_accum_sec: float = 0.0
        self._build_engine_and_window()

    def _build_ghost(self) -> BaseGhost:
        if self.ghost_mode == "classic":
            return ClassicGhostTeam()
        if self.ghost_mode == "random":
            return RandomGhost()
        return ChasingGhost()

    def _build_engine_and_window(self) -> None:
        state = GameState.from_file(self.map_paths[self.map_index])
        spec = AGENT_SPECS[self.agent_index]
        agent = spec.factory(state.num_ghosts)
        self._ghost_controller = self._build_ghost() if state.num_ghosts > 0 else None
        self.engine = GameEngine(state, agent, self._ghost_controller, seed=self.seed)
        self.prev_state = self.engine.state
        self._step_accum_sec = 0.0

        maze_w, maze_h = self.renderer.maze_pixel_size(state)
        win_w = maze_w + self.dashboard.width
        win_h = max(maze_h, self.MIN_WINDOW_HEIGHT)
        self.screen = pygame.display.set_mode((win_w, win_h))

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def step_once(self) -> None:
        if self.paused and not self.engine.state.is_terminal():
            self.prev_state = self.engine.state
            self.engine.step()
            self._step_accum_sec = 0.0

    def reset_episode(self) -> None:
        self.engine.pacman_agent.reset()
        self.engine.reset(seed=self.seed)
        self.prev_state = self.engine.state
        self._step_accum_sec = 0.0

    def select_agent(self, index: int) -> None:
        self.agent_index = index % len(AGENT_SPECS)
        spec = AGENT_SPECS[self.agent_index]
        self.engine.pacman_agent = spec.factory(self.engine.state.num_ghosts)
        self.engine.pacman_agent.reset()

    def next_map(self) -> None:
        self.map_index = (self.map_index + 1) % len(self.map_paths)
        self._build_engine_and_window()

    def toggle_ghost_type(self) -> None:
        idx = GHOST_MODES.index(self.ghost_mode)
        self.ghost_mode = GHOST_MODES[(idx + 1) % len(GHOST_MODES)]
        if self.engine.state.num_ghosts > 0:
            self._ghost_controller = self._build_ghost()
            self.engine.set_ghost_agents(self._ghost_controller)

    def toggle_overlay(self) -> None:
        self.show_overlay = not self.show_overlay

    def change_fps(self, delta: int) -> None:
        self.fps = max(config.MIN_FPS, min(config.MAX_FPS, self.fps + delta))

    def render_frame(self, interp_alpha: float = 1.0) -> None:
        self.screen.fill(config.COLOR_BG)

        ghost_targets: Optional[List[Tuple[int, Position]]] = None
        angry_indices: Set[int] = set()
        ghost_status = ""
        if isinstance(self._ghost_controller, ClassicGhostTeam) and self.engine.state.num_ghosts > 0:
            ghost_targets = self._ghost_controller.get_targets(self.engine.state)
            ghost_status = self._ghost_controller.get_team_status(self.engine.state)
            if self._ghost_controller.get_ghost(1).is_angry(self.engine.state):
                angry_indices.add(0)

        self.renderer.render(
            self.screen,
            self.engine.state,
            telemetry=self.engine.last_telemetry,
            show_overlay=self.show_overlay,
            prev_state=self.prev_state,
            interp_alpha=interp_alpha,
            ghost_targets=ghost_targets,
            angry_ghost_indices=angry_indices,
        )
        maze_w, _ = self.renderer.maze_pixel_size(self.engine.state)
        spec = AGENT_SPECS[self.agent_index]

        if self.engine.state.num_ghosts == 0:
            ghost_label = "None (0 ghosts)"
        elif self.ghost_mode == "classic":
            ghost_label = "Classic"
        elif self.ghost_mode == "random":
            ghost_label = "RandomGhost"
        else:
            ghost_label = "ChasingGhost"

        self.dashboard.render(
            self.screen,
            x_offset=maze_w,
            height=self.screen.get_height(),
            engine=self.engine,
            map_name=self.engine.state.maze.name,
            agent_label=spec.label,
            ghost_label=ghost_label,
            paused=self.paused,
            show_overlay=self.show_overlay,
            fps=self.fps,
            ghost_status=ghost_status,
        )
        pygame.display.flip()

    def run_smoke_test(self) -> None:
        """Exercise all hotkeys and frame rendering headlessly for automated verification."""
        self.render_frame(interp_alpha=1.0)
        assert handle_keydown(pygame.K_SPACE, self) is True
        assert self.paused is True
        steps_before = self.engine.state.steps
        assert handle_keydown(pygame.K_n, self) is True
        assert self.engine.state.steps == steps_before + 1
        assert handle_keydown(pygame.K_v, self) is True
        assert self.show_overlay is False
        assert handle_keydown(pygame.K_v, self) is True
        assert self.show_overlay is True

        expected_next_ghost = GHOST_MODES[
            (GHOST_MODES.index(self.ghost_mode) + 1) % len(GHOST_MODES)
        ]
        assert handle_keydown(pygame.K_g, self) is True
        assert self.ghost_mode == expected_next_ghost

        assert handle_keydown(pygame.K_UP, self) is True
        assert handle_keydown(pygame.K_DOWN, self) is True

        # Switch through all 8 agents (1-8)
        for key in (
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_5,
            pygame.K_6,
            pygame.K_7,
            pygame.K_8,
        ):
            assert handle_keydown(key, self) is True
            self.render_frame(interp_alpha=0.5)

        # Cycle maps and reset
        assert handle_keydown(pygame.K_m, self) is True
        self.render_frame(interp_alpha=1.0)
        assert handle_keydown(pygame.K_r, self) is True
        assert self.engine.state.steps == 0
        assert handle_keydown(pygame.K_SPACE, self) is True
        assert self.paused is False
        self.prev_state = self.engine.state
        self.engine.step()
        self.render_frame(interp_alpha=1.0)

    def run(self) -> None:
        """Main interactive Pygame loop with 60 FPS smooth tile interpolation."""
        try:
            while self.running:
                dt = self.clock.tick(config.RENDER_FPS) / 1000.0
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                    elif event.type == pygame.KEYDOWN:
                        if not handle_keydown(event.key, self):
                            self.running = False

                step_interval = 1.0 / self.fps
                if not self.paused and not self.engine.state.is_terminal():
                    self._step_accum_sec += dt
                    while (
                        self._step_accum_sec >= step_interval
                        and not self.engine.state.is_terminal()
                    ):
                        self._step_accum_sec -= step_interval
                        self.prev_state = self.engine.state
                        self.engine.step()

                if self.paused or self.engine.state.is_terminal():
                    alpha = 1.0
                else:
                    alpha = min(1.0, self._step_accum_sec * self.fps)

                self.render_frame(interp_alpha=alpha)
        finally:
            pygame.quit()


def _resolve_map_index(map_arg: str) -> int:
    if map_arg.isdigit():
        return int(map_arg) % len(config.MAP_FILES)
    normalized = map_arg.replace("\\", "/").lower()
    for idx, rel in enumerate(config.MAP_FILES):
        if (
            rel.lower() == normalized
            or Path(rel).stem.lower() == normalized
            or Path(rel).name.lower() == normalized
        ):
            return idx
    raise ValueError(f"Unknown map {map_arg!r}; available: {config.MAP_FILES}")


def _resolve_agent_index(agent_arg: str) -> int:
    key = agent_arg.strip().lower()
    for idx, spec in enumerate(AGENT_SPECS):
        if spec.key == key:
            return idx
    keys = [spec.key for spec in AGENT_SPECS]
    raise ValueError(f"Unknown agent {agent_arg!r}; available: {keys}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pac-Man AI Interactive Demo")
    parser.add_argument(
        "--map",
        default="05_classic_4ghosts",
        help="Map index (0-4) or map name/path (default: 05_classic_4ghosts)",
    )
    parser.add_argument(
        "--agent",
        default="alphabeta",
        help="Agent key: bfs, dfs, ucs, astar, reflex, minimax, alphabeta, expectimax",
    )
    parser.add_argument(
        "--ghost",
        choices=list(GHOST_MODES),
        default="classic",
        help="Ghost controller type (default: classic)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    parser.add_argument(
        "--fps",
        type=int,
        default=config.DEFAULT_FPS,
        help="Simulation speed in tiles/sec (default: 2 = 0.5s/tile)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run automated UI & hotkey verification and exit",
    )
    args = parser.parse_args(argv)

    app = PacManDemoApp(
        map_index=_resolve_map_index(args.map),
        agent_index=_resolve_agent_index(args.agent),
        ghost_mode=args.ghost,
        seed=args.seed,
        fps=args.fps,
    )
    if args.smoke_test:
        try:
            app.run_smoke_test()
            print("Smoke test PASSED: all hotkeys, agents, maps, and rendering verified.")
        finally:
            pygame.quit()
        return 0

    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
