"""Immutable maze representation and .txt map loader."""

from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import config
from core.types import CARDINAL_ACTIONS, Action, Position


@dataclass(frozen=True)
class Maze:
    """Immutable static layout of a Pac-Man map."""

    name: str
    width: int
    height: int
    walls: Tuple[Tuple[bool, ...], ...]  # walls[y][x]
    pacman_start: Position
    ghost_starts: Tuple[Position, ...]
    initial_foods: FrozenSet[Position]
    initial_capsules: FrozenSet[Position]

    @classmethod
    def from_lines(cls, lines: Sequence[str], name: str = "custom") -> "Maze":
        """Parse and validate a rectangular enclosed Pac-Man maze from lines."""
        cleaned = [line.rstrip("\r\n") for line in lines]
        while cleaned and cleaned[-1] == "":
            cleaned.pop()

        if not cleaned:
            raise ValueError(f"Map '{name}' is empty.")

        height = len(cleaned)
        width = len(cleaned[0])
        if height < 3 or width < 3:
            raise ValueError(
                f"Map '{name}' must be at least 3x3 (got {width}x{height})."
            )

        for y, row in enumerate(cleaned):
            if len(row) != width:
                raise ValueError(
                    f"Map '{name}' is not rectangular: row {y} has length {len(row)}, expected {width}."
                )

        walls_rows: List[Tuple[bool, ...]] = []
        pacman_start: Optional[Position] = None
        ghost_starts: List[Position] = []
        foods: Set[Position] = set()
        capsules: Set[Position] = set()

        for y, row in enumerate(cleaned):
            wall_row: List[bool] = []
            for x, ch in enumerate(row):
                if ch not in config.VALID_MAP_CHARS:
                    raise ValueError(
                        f"Map '{name}' contains invalid character {ch!r} at ({x}, {y})."
                    )

                is_border = x == 0 or x == width - 1 or y == 0 or y == height - 1
                if is_border and ch != config.WALL_CHAR:
                    raise ValueError(
                        f"Map '{name}' must be enclosed by '{config.WALL_CHAR}' walls; "
                        f"found {ch!r} on border at ({x}, {y})."
                    )

                if ch == config.WALL_CHAR:
                    wall_row.append(True)
                else:
                    wall_row.append(False)
                    pos = (x, y)
                    if ch == config.PACMAN_CHAR:
                        if pacman_start is not None:
                            raise ValueError(
                                f"Map '{name}' must contain exactly one '{config.PACMAN_CHAR}'."
                            )
                        pacman_start = pos
                    elif ch == config.GHOST_CHAR:
                        ghost_starts.append(pos)
                    elif ch == config.FOOD_CHAR:
                        foods.add(pos)
                    elif ch == config.CAPSULE_CHAR:
                        capsules.add(pos)

            walls_rows.append(tuple(wall_row))

        if pacman_start is None:
            raise ValueError(
                f"Map '{name}' must contain exactly one '{config.PACMAN_CHAR}'."
            )

        return cls(
            name=name,
            width=width,
            height=height,
            walls=tuple(walls_rows),
            pacman_start=pacman_start,
            ghost_starts=tuple(ghost_starts),
            initial_foods=frozenset(foods),
            initial_capsules=frozenset(capsules),
        )

    @classmethod
    def from_string(cls, text: str, name: str = "custom") -> "Maze":
        """Parse a maze from a multi-line string."""
        return cls.from_lines(text.splitlines(), name=name)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "Maze":
        """Load and parse a maze from a .txt file."""
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        return cls.from_string(text, name=file_path.stem)

    def in_bounds(self, pos: Position) -> bool:
        """Return True if pos lies within the maze dimensions."""
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def is_wall(self, pos: Position) -> bool:
        """Return True if pos is out of bounds or occupied by a wall."""
        if not self.in_bounds(pos):
            return True
        x, y = pos
        return self.walls[y][x]

    def get_neighbors(self, pos: Position) -> List[Tuple[Action, Position]]:
        """Return reachable cardinal (action, next_pos) pairs from pos."""
        neighbors: List[Tuple[Action, Position]] = []
        for action in CARDINAL_ACTIONS:
            next_pos = action.apply(pos)
            if not self.is_wall(next_pos):
                neighbors.append((action, next_pos))
        return neighbors
