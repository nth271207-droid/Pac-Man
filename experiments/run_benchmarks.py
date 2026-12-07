"""Headless automated benchmarks for Search and Adversarial AI agents."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.adversarial_agents import (  # noqa: E402
    AlphaBetaAgent,
    ExpectimaxAgent,
    MinimaxAgent,
    ReflexAgent,
)
from agents.base import BaseAgent, BaseGhost  # noqa: E402
from agents.ghosts import ChasingGhost, RandomGhost  # noqa: E402
from agents.search_agents import AStarAgent, BFSAgent, DFSAgent, UCSAgent  # noqa: E402
from core.engine import GameEngine  # noqa: E402
from core.state import GameState  # noqa: E402

SEARCH_MAPS = [
    "maps/01_small_search.txt",
    "maps/02_deadend_search.txt",
]

ADVERSARIAL_MAPS = [
    "maps/03_medium_2ghosts.txt",
    "maps/04_open_arena.txt",
    "maps/05_classic_4ghosts.txt",
]

SEARCH_AGENTS = ("BFS", "DFS", "UCS", "A*")
ADVERSARIAL_AGENTS = ("Reflex", "Minimax", "Alpha-Beta", "Expectimax")
GHOST_TYPES = ("RandomGhost", "ChasingGhost")


def _make_search_agent(name: str) -> BaseAgent:
    if name == "BFS":
        return BFSAgent(mode="nearest")
    if name == "DFS":
        return DFSAgent(mode="nearest")
    if name == "UCS":
        return UCSAgent(mode="nearest")
    if name == "A*":
        return AStarAgent(mode="nearest")
    raise ValueError(f"Unknown search agent: {name}")


def _make_adversarial_agent(name: str, num_ghosts: int) -> BaseAgent:
    depth = 1 if num_ghosts >= 4 else 2
    if name == "Reflex":
        return ReflexAgent()
    if name == "Minimax":
        return MinimaxAgent(depth=depth)
    if name == "Alpha-Beta":
        return AlphaBetaAgent(depth=depth)
    if name == "Expectimax":
        return ExpectimaxAgent(depth=depth)
    raise ValueError(f"Unknown adversarial agent: {name}")


def _make_ghost(ghost_type: str) -> BaseGhost:
    if ghost_type == "RandomGhost":
        return RandomGhost()
    if ghost_type == "ChasingGhost":
        return ChasingGhost()
    raise ValueError(f"Unknown ghost type: {ghost_type}")


def run_search_benchmarks(results_dir: Path) -> Path:
    """Run Experiment 1 (BFS, DFS, UCS, A*) and save results/search_metrics.csv."""
    rows: List[Dict[str, Any]] = []
    for map_rel in SEARCH_MAPS:
        state = GameState.from_file(PROJECT_ROOT / map_rel)
        map_name = state.maze.name
        for algo in SEARCH_AGENTS:
            # Average time over 5 identical deterministic runs for stable timing
            metrics = None
            total_wall_ms = 0.0
            for _ in range(5):
                agent = _make_search_agent(algo)
                engine = GameEngine(state, agent, seed=0)
                t0 = time.perf_counter()
                metrics = engine.run()
                total_wall_ms += (time.perf_counter() - t0) * 1000.0
            assert metrics is not None
            rows.append(
                {
                    "map": map_name,
                    "algorithm": algo,
                    "path_cost": metrics.steps,
                    "nodes_expanded": metrics.total_nodes_expanded,
                    "max_frontier": metrics.max_frontier,
                    "time_ms": round(total_wall_ms / 5.0, 4),
                }
            )

    out_path = results_dir / "search_metrics.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "map",
                "algorithm",
                "path_cost",
                "nodes_expanded",
                "max_frontier",
                "time_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def _run_single_adversarial_task(
    task: Tuple[str, str, str, int]
) -> Dict[str, Any]:
    map_rel, ghost_type, agent_name, seed = task
    state = GameState.from_file(PROJECT_ROOT / map_rel)
    agent = _make_adversarial_agent(agent_name, state.num_ghosts)
    ghost = _make_ghost(ghost_type)
    engine = GameEngine(state, agent, ghost, seed=seed)
    metrics = engine.run()
    return {
        "map": state.maze.name,
        "ghost_type": ghost_type,
        "agent": agent_name,
        "seed": seed,
        "win": int(metrics.won),
        "score": metrics.score,
        "steps": metrics.steps,
        "avg_nodes_per_move": round(metrics.avg_nodes_per_move, 2),
        "avg_time_ms": round(metrics.avg_time_ms, 4),
    }


def run_adversarial_benchmarks(
    results_dir: Path,
    num_seeds: int = 20,
    max_workers: int = min(14, max(1, os.cpu_count() or 4)),
) -> Path:
    """Run Experiment 2 across maps, ghost types, agents, and fixed seeds."""
    # Order slowest tasks first to minimize tail latency across workers
    map_priority = {
        "maps/04_open_arena.txt": 0,
        "maps/03_medium_2ghosts.txt": 1,
        "maps/05_classic_4ghosts.txt": 2,
    }
    agent_priority = {
        "Expectimax": 0,
        "Minimax": 1,
        "Alpha-Beta": 2,
        "Reflex": 3,
    }
    tasks: List[Tuple[str, str, str, int]] = []
    for map_rel in ADVERSARIAL_MAPS:
        for ghost_type in GHOST_TYPES:
            for agent_name in ADVERSARIAL_AGENTS:
                for seed in range(num_seeds):
                    tasks.append((map_rel, ghost_type, agent_name, seed))

    tasks.sort(key=lambda t: (map_priority.get(t[0], 9), agent_priority.get(t[2], 9), t[1], t[3]))

    rows: List[Dict[str, Any]] = []
    total = len(tasks)
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_single_adversarial_task, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), start=1):
                rows.append(fut.result())
                if idx % 60 == 0 or idx == total:
                    print(f"[Adversarial] Completed {idx}/{total} games", flush=True)
    else:
        for idx, t in enumerate(tasks, start=1):
            rows.append(_run_single_adversarial_task(t))
            if idx % 60 == 0 or idx == total:
                print(f"[Adversarial] Completed {idx}/{total} games", flush=True)

    rows.sort(
        key=lambda r: (
            r["map"],
            GHOST_TYPES.index(r["ghost_type"]),
            ADVERSARIAL_AGENTS.index(r["agent"]),
            int(r["seed"]),
        )
    )

    out_path = results_dir / "adversarial_metrics.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "map",
                "ghost_type",
                "agent",
                "seed",
                "win",
                "score",
                "steps",
                "avg_nodes_per_move",
                "avg_time_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main() -> int:
    default_workers = min(14, max(1, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(description="Run Pac-Man AI headless benchmarks")
    parser.add_argument("--seeds", type=int, default=20, help="Number of seeds per config")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel worker processes (default: {default_workers})",
    )
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    search_csv = run_search_benchmarks(results_dir)
    print(f"[Search] Saved {search_csv}", flush=True)

    adv_csv = run_adversarial_benchmarks(
        results_dir, num_seeds=args.seeds, max_workers=args.workers
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[Adversarial] Saved {adv_csv} ({args.seeds} seeds/config) in {elapsed:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
