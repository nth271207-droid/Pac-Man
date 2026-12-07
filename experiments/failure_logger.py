"""Detect, log, and render typical AI failure cases (oscillation, dead-end trap, timeout)."""

import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pygame  # noqa: E402

from agents.adversarial_agents import (  # noqa: E402
    AlphaBetaAgent,
    ExpectimaxAgent,
    MinimaxAgent,
    ReflexAgent,
)
from agents.base import BaseAgent, BaseGhost  # noqa: E402
from agents.ghosts import ChasingGhost, RandomGhost  # noqa: E402
from agents.heuristics import manhattan_distance  # noqa: E402
from core.engine import GameEngine  # noqa: E402
from core.state import GameState  # noqa: E402
from core.types import Position  # noqa: E402
from ui.renderer import MazeRenderer  # noqa: E402

AGENT_KEY_MAP = {
    "Reflex": "reflex",
    "Minimax": "minimax",
    "Alpha-Beta": "alphabeta",
    "Expectimax": "expectimax",
}

GHOST_KEY_MAP = {
    "RandomGhost": "random",
    "ChasingGhost": "chasing",
}


@dataclass
class FailureEvent:
    """Recorded failure case with exact seed, step, snapshot path, and replay command."""

    map_name: str
    agent_name: str
    ghost_type: str
    seed: int
    step: int
    failure_type: str
    pacman_pos: Tuple[int, int]
    ghost_positions: List[Tuple[int, int]]
    score: int
    snapshot_path: str
    replay_cmd: str


def detect_oscillation(history: Sequence[Position], min_bounces: int = 4) -> bool:
    """Return True if the tail of history alternates A-B-A-B... for >= min_bounces moves."""
    needed = min_bounces + 1
    if len(history) < needed:
        return False
    tail = history[-needed:]
    a, b = tail[0], tail[1]
    if a == b:
        return False
    return all(pos == (a if idx % 2 == 0 else b) for idx, pos in enumerate(tail))


def detect_dead_end_loss(state: GameState) -> bool:
    """Return True if Pac-Man lost via dead-end or corridor trap (excluding timeouts)."""
    if not state.is_lose() or state.steps >= state.max_steps:
        return False

    neighbors = [pos for _, pos in state.maze.get_neighbors(state.pacman_pos)]
    if len(neighbors) <= 1:
        return True

    normal_ghosts = [g.pos for g in state.ghosts if not g.is_scared]
    if not normal_ghosts:
        return False

    # Every walkable exit is blocked or within 1 step of a normal ghost
    return all(
        any(manhattan_distance(nb, gpos) <= 1 for gpos in normal_ghosts)
        for nb in neighbors
    )


def _make_agent(name: str, num_ghosts: int) -> BaseAgent:
    depth = 1 if num_ghosts >= 4 else 2
    if name == "Reflex":
        return ReflexAgent()
    if name == "Minimax":
        return MinimaxAgent(depth=depth)
    if name == "Alpha-Beta":
        return AlphaBetaAgent(depth=depth)
    if name == "Expectimax":
        return ExpectimaxAgent(depth=depth)
    raise ValueError(f"Unknown agent: {name}")


def _make_ghost(name: str) -> BaseGhost:
    if name == "RandomGhost":
        return RandomGhost()
    if name == "ChasingGhost":
        return ChasingGhost()
    raise ValueError(f"Unknown ghost: {name}")


def _select_candidates(
    csv_path: Path, max_candidates: int = 24
) -> List[Tuple[str, str, str, int]]:
    """Select diverse losing / high-step episodes from adversarial_metrics.csv."""
    if not csv_path.exists():
        return [
            ("03_medium_2ghosts", "ChasingGhost", "Alpha-Beta", 0),
            ("03_medium_2ghosts", "ChasingGhost", "Reflex", 0),
            ("04_open_arena", "ChasingGhost", "Expectimax", 0),
            ("05_classic_4ghosts", "ChasingGhost", "Alpha-Beta", 0),
            ("05_classic_4ghosts", "RandomGhost", "Alpha-Beta", 1),
        ]

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    selected: List[Tuple[str, str, str, int]] = []
    seen_buckets = set()

    # 1. Prioritize timeout / near-timeout games (high steps, win=0 -> likely oscillation)
    high_step_losses = [
        r for r in rows if int(r["win"]) == 0 and int(r["steps"]) >= 300
    ]
    high_step_losses.sort(key=lambda r: int(r["steps"]), reverse=True)
    for r in high_step_losses:
        bucket = (r["map"], r["ghost_type"], r["agent"], "high")
        if bucket not in seen_buckets:
            seen_buckets.add(bucket)
            selected.append((r["map"], r["ghost_type"], r["agent"], int(r["seed"])))
            if len(selected) >= max_candidates // 2:
                break

    # 2. Pick representative quick/mid-game losses across maps and agents
    losses = [r for r in rows if int(r["win"]) == 0 and int(r["steps"]) < 300]
    for r in losses:
        bucket = (r["map"], r["ghost_type"], r["agent"], "loss")
        if bucket not in seen_buckets:
            seen_buckets.add(bucket)
            selected.append((r["map"], r["ghost_type"], r["agent"], int(r["seed"])))
            if len(selected) >= max_candidates:
                break

    return selected


def scan_and_log_failures(
    results_dir: Optional[Path] = None,
    max_events: int = 12,
) -> List[FailureEvent]:
    """Replay candidate episodes, detect failures, save PNG snapshots and Markdown/JSON logs."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()

    res_dir = results_dir or (PROJECT_ROOT / "results")
    failures_dir = res_dir / "failures"
    failures_dir.mkdir(parents=True, exist_ok=True)
    renderer = MazeRenderer()

    candidates = _select_candidates(res_dir / "adversarial_metrics.csv")
    events: List[FailureEvent] = []
    type_counts: Dict[str, int] = {"OSCILLATION": 0, "DEAD_END_LOSS": 0, "TIMEOUT_LOSS": 0}

    try:
        for map_name, ghost_type, agent_name, seed in candidates:
            if len(events) >= max_events:
                break

            map_path = PROJECT_ROOT / "maps" / f"{map_name}.txt"
            state = GameState.from_file(map_path)
            agent = _make_agent(agent_name, state.num_ghosts)
            ghost = _make_ghost(ghost_type)
            engine = GameEngine(state, agent, ghost, seed=seed)

            oscillation_logged = False
            while not engine.state.is_terminal():
                curr_state, telemetry = engine.step()
                failure_type: Optional[str] = None

                if not oscillation_logged and detect_oscillation(engine.pacman_history):
                    failure_type = "OSCILLATION"
                    oscillation_logged = True
                elif curr_state.is_lose():
                    if curr_state.steps >= curr_state.max_steps:
                        failure_type = "TIMEOUT_LOSS"
                    elif detect_dead_end_loss(curr_state):
                        failure_type = "DEAD_END_LOSS"

                if failure_type is not None and type_counts[failure_type] < 4:
                    type_counts[failure_type] += 1
                    idx = len(events) + 1
                    snap_name = (
                        f"{idx:02d}_{failure_type.lower()}_{map_name}_{AGENT_KEY_MAP[agent_name]}_seed{seed}_step{curr_state.steps}.png"
                    )
                    snap_path = failures_dir / snap_name
                    surf = renderer.render_state_to_surface(
                        curr_state, telemetry=telemetry, show_overlay=True
                    )
                    pygame.image.save(surf, str(snap_path))

                    replay_cmd = (
                        f"python main.py --map {map_name} "
                        f"--agent {AGENT_KEY_MAP[agent_name]} "
                        f"--ghost {GHOST_KEY_MAP[ghost_type]} --seed {seed}"
                    )
                    events.append(
                        FailureEvent(
                            map_name=map_name,
                            agent_name=agent_name,
                            ghost_type=ghost_type,
                            seed=seed,
                            step=curr_state.steps,
                            failure_type=failure_type,
                            pacman_pos=curr_state.pacman_pos,
                            ghost_positions=[g.pos for g in curr_state.ghosts],
                            score=curr_state.score,
                            snapshot_path=f"results/failures/{snap_name}",
                            replay_cmd=replay_cmd,
                        )
                    )
                    if len(events) >= max_events:
                        break
    finally:
        pygame.quit()

    json_path = res_dir / "failure_cases.json"
    json_path.write_text(
        json.dumps([asdict(e) for e in events], indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Nhật ký Phân tích Tình huống Lỗi (Failure Analysis)",
        "",
        "Các tình huống lỗi điển hình được phát hiện tự động từ benchmark để phục vụ quan sát, tái hiện và chụp ảnh phân tích trong báo cáo.",
        "",
        "| # | Loại lỗi | Bản đồ | Agent | Ghost | Seed | Step | Score | Ảnh chụp | Lệnh tái hiện |",
        "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for i, ev in enumerate(events, start=1):
        md_lines.append(
            f"| {i} | `{ev.failure_type}` | `{ev.map_name}` | {ev.agent_name} | "
            f"{ev.ghost_type} | {ev.seed} | {ev.step} | {ev.score} | "
            f"`{ev.snapshot_path}` | `{ev.replay_cmd}` |"
        )
    if not events:
        md_lines.append("| - | Không phát hiện lỗi trong tập mẫu | - | - | - | - | - | - | - | - |")

    (res_dir / "failure_analysis.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return events


if __name__ == "__main__":
    logged = scan_and_log_failures()
    print(f"Logged {len(logged)} failure cases to results/failure_analysis.md and results/failures/")
