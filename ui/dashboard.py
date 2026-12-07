"""Live Dashboard panel and interactive keyboard shortcut dispatcher."""

from dataclasses import dataclass
from typing import Any, Callable, List, Tuple

import pygame

import config
from agents.adversarial_agents import (
    AlphaBetaAgent,
    ExpectimaxAgent,
    MinimaxAgent,
    ReflexAgent,
)
from agents.base import BaseAgent
from agents.search_agents import AStarAgent, BFSAgent, DFSAgent, UCSAgent
from core.engine import GameEngine
from core.state import GameState


@dataclass(frozen=True)
class AgentSpec:
    """Descriptor linking a hotkey digit (1-8), key, label, and constructor."""

    hotkey_num: int
    key: str
    label: str
    factory: Callable[[int], BaseAgent]


def _make_minimax(num_ghosts: int) -> BaseAgent:
    return MinimaxAgent(depth=1 if num_ghosts >= 4 else 2)


def _make_alphabeta(num_ghosts: int) -> BaseAgent:
    return AlphaBetaAgent(depth=2)


def _make_expectimax(num_ghosts: int) -> BaseAgent:
    return ExpectimaxAgent(depth=1 if num_ghosts >= 4 else 2)


AGENT_SPECS: Tuple[AgentSpec, ...] = (
    AgentSpec(1, "bfs", "BFS (Nearest)", lambda _: BFSAgent(mode="nearest")),
    AgentSpec(2, "dfs", "DFS (Nearest)", lambda _: DFSAgent(mode="nearest")),
    AgentSpec(3, "ucs", "UCS (Nearest)", lambda _: UCSAgent(mode="nearest")),
    AgentSpec(4, "astar", "A* (Nearest)", lambda _: AStarAgent(mode="nearest")),
    AgentSpec(5, "reflex", "Reflex", lambda _: ReflexAgent()),
    AgentSpec(6, "minimax", "Minimax", _make_minimax),
    AgentSpec(7, "alphabeta", "Alpha-Beta", _make_alphabeta),
    AgentSpec(8, "expectimax", "Expectimax", _make_expectimax),
)

DIGIT_KEY_TO_INDEX = {
    pygame.K_1: 0,
    pygame.K_2: 1,
    pygame.K_3: 2,
    pygame.K_4: 3,
    pygame.K_5: 4,
    pygame.K_6: 5,
    pygame.K_7: 6,
    pygame.K_8: 7,
    pygame.K_KP1: 0,
    pygame.K_KP2: 1,
    pygame.K_KP3: 2,
    pygame.K_KP4: 3,
    pygame.K_KP5: 4,
    pygame.K_KP6: 5,
    pygame.K_KP7: 6,
    pygame.K_KP8: 7,
}


class Dashboard:
    """Renders the right-hand telemetry & controls panel."""

    def __init__(self, width: int = config.DASHBOARD_WIDTH) -> None:
        self.width = width
        if not pygame.font.get_init():
            pygame.font.init()
        self.title_font = pygame.font.SysFont("consolas", 18, bold=True)
        self.label_font = pygame.font.SysFont("consolas", 14, bold=False)
        self.bold_font = pygame.font.SysFont("consolas", 14, bold=True)
        self.small_font = pygame.font.SysFont("consolas", 12, bold=False)

    def render(
        self,
        surface: pygame.Surface,
        x_offset: int,
        height: int,
        engine: GameEngine,
        map_name: str,
        agent_label: str,
        ghost_label: str,
        paused: bool,
        show_overlay: bool,
        fps: int,
        ghost_status: str = "",
    ) -> None:
        """Draw telemetry metrics and hotkey reference onto the right sidebar."""
        panel_rect = pygame.Rect(x_offset, 0, self.width, height)
        pygame.draw.rect(surface, config.COLOR_DASHBOARD_BG, panel_rect)
        pygame.draw.line(
            surface,
            config.COLOR_DASHBOARD_BORDER,
            (x_offset, 0),
            (x_offset, height),
            2,
        )

        x = x_offset + 14
        y = 12
        state: GameState = engine.state
        metrics = engine.metrics

        header = self.title_font.render("PAC-MAN AI DEMO", True, config.COLOR_ACCENT)
        surface.blit(header, (x, y))
        y += 28

        if state.is_win():
            status_text, status_col = "WIN", config.COLOR_WIN
        elif state.is_lose():
            status_text, status_col = "LOSE", config.COLOR_LOSE
        elif paused:
            status_text, status_col = "PAUSED", config.COLOR_FOOD
        else:
            status_text, status_col = "RUNNING", config.COLOR_WIN

        ghost_display = f"{ghost_label} ({ghost_status})" if ghost_status else ghost_label
        speed_display = f"{fps} tile/s ({1.0 / fps:.2f}s/tile)"

        rows: List[Tuple[str, str, Tuple[int, int, int]]] = [
            ("Map", map_name, config.COLOR_TEXT),
            ("Agent", agent_label, config.COLOR_ACCENT),
            ("Ghost", ghost_display, config.COLOR_TEXT),
            ("Status", status_text, status_col),
            ("Score", str(state.score), config.COLOR_TEXT),
            ("Steps", f"{state.steps} / {state.max_steps}", config.COLOR_TEXT),
            ("Foods left", str(len(state.foods)), config.COLOR_TEXT),
            ("Last nodes", str(metrics.last_nodes_expanded), config.COLOR_TEXT),
            ("Total nodes", str(metrics.total_nodes_expanded), config.COLOR_TEXT),
            ("Avg time", f"{metrics.avg_time_ms:.2f} ms/step", config.COLOR_TEXT),
            ("Speed", speed_display, config.COLOR_TEXT_MUTED),
            ("Seed", str(engine.seed), config.COLOR_TEXT_MUTED),
            (
                "Overlay",
                "ON" if show_overlay else "OFF",
                config.COLOR_PATH_OVERLAY if show_overlay else config.COLOR_TEXT_MUTED,
            ),
        ]

        for label, value, val_color in rows:
            lbl_s = self.label_font.render(f"{label}:", True, config.COLOR_TEXT_MUTED)
            val_s = self.bold_font.render(value, True, val_color)
            surface.blit(lbl_s, (x, y))
            surface.blit(val_s, (x + 100, y))
            y += 20
            if y > height - 150:
                break

        y += 6
        pygame.draw.line(
            surface,
            config.COLOR_DASHBOARD_BORDER,
            (x, y),
            (x_offset + self.width - 14, y),
            1,
        )
        y += 8

        controls_title = self.bold_font.render("HOTKEYS", True, config.COLOR_ACCENT)
        surface.blit(controls_title, (x, y))
        y += 18

        shortcuts = [
            "Space : Pause / Resume",
            "N     : Step (when paused)",
            "R     : Restart episode",
            "1-8   : Switch AI agent",
            "M     : Next map",
            "G     : Cycle Ghost type",
            "V     : Toggle Overlay & Targets",
            "Up/Dn : Speed (tile/s)",
        ]
        for line in shortcuts:
            if y + 15 > height - 4:
                break
            txt = self.small_font.render(line, True, config.COLOR_TEXT_MUTED)
            surface.blit(txt, (x, y))
            y += 15


def handle_keydown(key: int, app: Any) -> bool:
    """Process a Pygame keydown event against PacManDemoApp. Return False to quit."""
    if key in (pygame.K_ESCAPE, pygame.K_q):
        return False
    if key == pygame.K_SPACE:
        app.toggle_pause()
    elif key == pygame.K_n:
        app.step_once()
    elif key == pygame.K_r:
        app.reset_episode()
    elif key == pygame.K_m:
        app.next_map()
    elif key == pygame.K_g:
        app.toggle_ghost_type()
    elif key == pygame.K_v:
        app.toggle_overlay()
    elif key == pygame.K_UP:
        app.change_fps(config.FPS_STEP)
    elif key == pygame.K_DOWN:
        app.change_fps(-config.FPS_STEP)
    elif key in DIGIT_KEY_TO_INDEX:
        app.select_agent(DIGIT_KEY_TO_INDEX[key])
    return True
