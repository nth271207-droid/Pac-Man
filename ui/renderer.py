"""Pygame maze renderer with smooth interpolation, search overlays, and snapshot support."""

import math
from typing import Any, List, Optional, Set, Tuple

import pygame

import config
from core.state import GameState
from core.types import Action, GhostState, Position


def _lerp_pixel(
    prev_pos: Optional[Position],
    curr_pos: Position,
    alpha: float,
    tile_size: int,
) -> Tuple[int, int]:
    """Interpolate grid-cell center in pixels, snapping on respawns or resets."""
    cx = curr_pos[0] * tile_size + tile_size // 2
    cy = curr_pos[1] * tile_size + tile_size // 2
    if prev_pos is None or alpha >= 1.0:
        return cx, cy

    dist = abs(curr_pos[0] - prev_pos[0]) + abs(curr_pos[1] - prev_pos[1])
    if dist > 1:
        return cx, cy

    px = prev_pos[0] * tile_size + tile_size // 2
    py = prev_pos[1] * tile_size + tile_size // 2
    t = max(0.0, min(1.0, alpha))
    return int(round(px + (cx - px) * t)), int(round(py + (cy - py) * t))


class MazeRenderer:
    """Renders GameState, AI search overlays, ghost targets, and end-of-game banners."""

    def __init__(self, tile_size: int = config.TILE_SIZE) -> None:
        self.tile_size = tile_size
        if not pygame.font.get_init():
            pygame.font.init()
        self.banner_font = pygame.font.SysFont("consolas", 28, bold=True)
        self.sub_font = pygame.font.SysFont("consolas", 15, bold=True)
        self._mouth_tick = 0

    def maze_pixel_size(self, state: GameState) -> Tuple[int, int]:
        """Return (width_px, height_px) needed for the maze viewport."""
        return state.width * self.tile_size, state.height * self.tile_size

    def render(
        self,
        surface: pygame.Surface,
        state: GameState,
        telemetry: Any = None,
        show_overlay: bool = True,
        tick: Optional[int] = None,
        prev_state: Optional[GameState] = None,
        interp_alpha: float = 1.0,
        ghost_targets: Optional[List[Tuple[int, Position]]] = None,
        angry_ghost_indices: Optional[Set[int]] = None,
    ) -> None:
        """Draw the maze, overlays, collectibles, interpolated Pac-Man, and ghosts."""
        if tick is None:
            self._mouth_tick += 1
            anim_tick = self._mouth_tick
        else:
            anim_tick = tick

        ts = self.tile_size
        maze_w, maze_h = self.maze_pixel_size(state)
        pygame.draw.rect(surface, config.COLOR_PATH, pygame.Rect(0, 0, maze_w, maze_h))

        # Draw walls
        for y in range(state.height):
            row = state.walls[y]
            for x in range(state.width):
                if row[x]:
                    rect = pygame.Rect(x * ts, y * ts, ts, ts)
                    pygame.draw.rect(surface, config.COLOR_WALL, rect, border_radius=4)
                    pygame.draw.rect(
                        surface, config.COLOR_WALL_BORDER, rect, width=1, border_radius=4
                    )

        # Draw search overlay & ghost target markers
        if show_overlay:
            if telemetry is not None:
                self._draw_overlay(surface, state, telemetry)
            if ghost_targets:
                self._draw_ghost_targets(surface, state, ghost_targets)

        # Draw food pellets
        food_r = max(3, ts // 8)
        for fx, fy in state.foods:
            cx = fx * ts + ts // 2
            cy = fy * ts + ts // 2
            pygame.draw.circle(surface, config.COLOR_FOOD, (cx, cy), food_r)

        # Draw power capsules
        cap_r = max(6, ts // 4)
        for cx_grid, cy_grid in state.capsules:
            cx = cx_grid * ts + ts // 2
            cy = cy_grid * ts + ts // 2
            pygame.draw.circle(surface, config.COLOR_CAPSULE, (cx, cy), cap_r)
            pygame.draw.circle(surface, (255, 245, 210), (cx, cy), max(2, cap_r // 2))

        # Draw Pac-Man with smooth interpolation
        prev_pac = prev_state.pacman_pos if prev_state is not None else None
        pac_px, pac_py = _lerp_pixel(prev_pac, state.pacman_pos, interp_alpha, ts)
        self._draw_pacman(surface, state, pac_px, pac_py, anim_tick)

        # Draw Ghosts with smooth interpolation
        angry_set = angry_ghost_indices or set()
        for idx, ghost in enumerate(state.ghosts):
            prev_g = (
                prev_state.ghosts[idx].pos
                if prev_state is not None and idx < len(prev_state.ghosts)
                else None
            )
            gx_px, gy_px = _lerp_pixel(prev_g, ghost.pos, interp_alpha, ts)
            self._draw_ghost(
                surface,
                ghost,
                idx,
                gx_px,
                gy_px,
                anim_tick,
                is_angry=(idx in angry_set),
            )

        # Draw terminal banner
        if state.is_terminal():
            self._draw_terminal_banner(surface, state, maze_w, maze_h)

    def render_state_to_surface(
        self,
        state: GameState,
        telemetry: Any = None,
        show_overlay: bool = True,
    ) -> pygame.Surface:
        """Render a state onto a standalone offscreen Surface (used for failure snapshots)."""
        w, h = self.maze_pixel_size(state)
        surf = pygame.Surface((w, h))
        self.render(surf, state, telemetry=telemetry, show_overlay=show_overlay, tick=1)
        return surf

    def _draw_overlay(
        self, surface: pygame.Surface, state: GameState, telemetry: Any
    ) -> None:
        ts = self.tile_size
        visited = getattr(telemetry, "visited_cells", None) or ()
        if visited:
            overlay_tile = pygame.Surface((ts, ts), pygame.SRCALPHA)
            overlay_tile.fill(config.COLOR_VISITED_OVERLAY)
            for vx, vy in visited:
                if 0 <= vx < state.width and 0 <= vy < state.height:
                    surface.blit(overlay_tile, (vx * ts, vy * ts))

        planned = getattr(telemetry, "planned_path", None) or []
        if len(planned) >= 2:
            points: List[Tuple[int, int]] = [
                (px * ts + ts // 2, py * ts + ts // 2) for px, py in planned
            ]
            pygame.draw.lines(surface, config.COLOR_PATH_OVERLAY, False, points, 3)
            for pt in points[1:]:
                pygame.draw.circle(surface, config.COLOR_PATH_OVERLAY, pt, 4)

    def _draw_ghost_targets(
        self,
        surface: pygame.Surface,
        state: GameState,
        ghost_targets: List[Tuple[int, Position]],
    ) -> None:
        ts = self.tile_size
        half = max(4, ts // 4)
        for idx, (tx, ty) in ghost_targets:
            if not (0 <= tx < state.width and 0 <= ty < state.height):
                continue
            color = config.COLOR_GHOST_PALETTE[idx % len(config.COLOR_GHOST_PALETTE)]
            cx = tx * ts + ts // 2
            cy = ty * ts + ts // 2
            pygame.draw.line(surface, color, (cx - half, cy - half), (cx + half, cy + half), 2)
            pygame.draw.line(surface, color, (cx - half, cy + half), (cx + half, cy - half), 2)

    def _draw_pacman(
        self,
        surface: pygame.Surface,
        state: GameState,
        cx: int,
        cy: int,
        anim_tick: int,
    ) -> None:
        ts = self.tile_size
        radius = max(8, int(ts * 0.4))

        pygame.draw.circle(surface, config.COLOR_PACMAN, (cx, cy), radius)

        # Directional animated mouth wedge
        mouth_open = (anim_tick % 16) < 10
        if mouth_open:
            angle_map = {
                Action.EAST: 0.0,
                Action.NORTH: -math.pi / 2,
                Action.WEST: math.pi,
                Action.SOUTH: math.pi / 2,
                Action.STOP: 0.0,
            }
            theta = angle_map.get(state.pacman_dir, 0.0)
            spread = 0.52
            p1 = (
                cx + int((radius + 2) * math.cos(theta - spread)),
                cy + int((radius + 2) * math.sin(theta - spread)),
            )
            p2 = (
                cx + int((radius + 2) * math.cos(theta + spread)),
                cy + int((radius + 2) * math.sin(theta + spread)),
            )
            pygame.draw.polygon(surface, config.COLOR_PATH, [(cx, cy), p1, p2])

    def _draw_ghost(
        self,
        surface: pygame.Surface,
        ghost: GhostState,
        idx: int,
        cx: int,
        cy: int,
        anim_tick: int,
        is_angry: bool = False,
    ) -> None:
        ts = self.tile_size
        radius = max(8, int(ts * 0.38))

        if ghost.is_scared:
            if ghost.scared_timer <= 6 and (anim_tick % 12) < 6:
                body_color = config.COLOR_GHOST_SCARED_FLASH
            else:
                body_color = config.COLOR_GHOST_SCARED
        else:
            body_color = config.COLOR_GHOST_PALETTE[
                idx % len(config.COLOR_GHOST_PALETTE)
            ]

        # Dome + rectangular lower body
        pygame.draw.circle(surface, body_color, (cx, cy - 2), radius)
        body_rect = pygame.Rect(cx - radius, cy - 2, radius * 2, radius + 2)
        pygame.draw.rect(surface, body_color, body_rect, border_radius=3)

        # Eyes
        eye_dx = max(3, radius // 3)
        eye_r = max(2, radius // 4)
        pupil_dx, pupil_dy = ghost.direction.to_vector()
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            ey = cy - 3
            pygame.draw.circle(surface, (255, 255, 255), (ex, ey), eye_r)
            if not ghost.is_scared:
                pygame.draw.circle(
                    surface,
                    (20, 35, 110),
                    (ex + pupil_dx, ey + pupil_dy),
                    max(1, eye_r // 2),
                )

        # Angry eyebrows for Blinky in Angry mode
        if is_angry and not ghost.is_scared:
            pygame.draw.line(
                surface,
                (255, 255, 255),
                (cx - eye_dx - 3, cy - 8),
                (cx - 1, cy - 5),
                2,
            )
            pygame.draw.line(
                surface,
                (255, 255, 255),
                (cx + eye_dx + 3, cy - 8),
                (cx + 1, cy - 5),
                2,
            )

    def _draw_terminal_banner(
        self, surface: pygame.Surface, state: GameState, width: int, height: int
    ) -> None:
        banner = pygame.Surface((width, 64), pygame.SRCALPHA)
        banner.fill((10, 12, 22, 205))
        y_top = max(0, (height - 64) // 2)
        surface.blit(banner, (0, y_top))

        if state.is_win():
            title = "VICTORY!"
            color = config.COLOR_WIN
        else:
            title = "GAME OVER"
            color = config.COLOR_LOSE

        title_surf = self.banner_font.render(title, True, color)
        hint_surf = self.sub_font.render(
            f"Score: {state.score}  |  Press R to Restart", True, config.COLOR_TEXT
        )
        surface.blit(title_surf, title_surf.get_rect(center=(width // 2, y_top + 22)))
        surface.blit(hint_surf, hint_surf.get_rect(center=(width // 2, y_top + 48)))
