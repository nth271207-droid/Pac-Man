"""Global configuration constants for Pac-Man AI (pure Python, no pygame)."""

# Scoring & Game Rules
STEP_PENALTY = -1
FOOD_REWARD = 10
CAPSULE_REWARD = 50
SCARED_GHOST_REWARD = 200
WIN_REWARD = 500
LOSE_PENALTY = -500
SCARED_DURATION = 30
MAX_STEPS = 500

# Map Character Symbols
WALL_CHAR = "#"
FOOD_CHAR = "."
CAPSULE_CHAR = "o"
PACMAN_CHAR = "P"
GHOST_CHAR = "G"
EMPTY_CHAR = " "
VALID_MAP_CHARS = frozenset(
    {WALL_CHAR, FOOD_CHAR, CAPSULE_CHAR, PACMAN_CHAR, GHOST_CHAR, EMPTY_CHAR}
)

# Map File Paths
MAPS_DIR = "maps"
MAP_FILES = [
    "maps/01_small_search.txt",
    "maps/02_deadend_search.txt",
    "maps/03_medium_2ghosts.txt",
    "maps/04_open_arena.txt",
    "maps/05_classic_4ghosts.txt",
]

# UI Layout & Timing Constants
TILE_SIZE = 32
DASHBOARD_WIDTH = 320
DEFAULT_FPS = 2
MIN_FPS = 1
MAX_FPS = 20
FPS_STEP = 1
RENDER_FPS = 60
TILE_STEP_SECONDS = 0.5

# Classic Ghost Scatter / Chase Wave Durations (in game steps)
CLASSIC_SCATTER_STEPS = 10
CLASSIC_CHASE_STEPS = 30

# Color Palette (RGB / RGBA tuples)
COLOR_BG = (12, 14, 24)
COLOR_WALL = (26, 54, 148)
COLOR_WALL_BORDER = (66, 125, 245)
COLOR_PATH = (18, 22, 36)
COLOR_FOOD = (255, 220, 140)
COLOR_CAPSULE = (255, 180, 90)
COLOR_PACMAN = (255, 225, 30)
COLOR_GHOST_PALETTE = (
    (235, 64, 52),   # Red (Blinky)
    (255, 145, 210), # Pink (Pinky)
    (52, 225, 235),  # Cyan (Inky)
    (255, 165, 50),  # Orange (Clyde)
)
COLOR_GHOST_SCARED = (45, 95, 235)
COLOR_GHOST_SCARED_FLASH = (235, 240, 255)
COLOR_VISITED_OVERLAY = (65, 165, 255, 70)
COLOR_PATH_OVERLAY = (80, 240, 150)
COLOR_DASHBOARD_BG = (20, 24, 38)
COLOR_DASHBOARD_BORDER = (55, 65, 95)
COLOR_TEXT = (238, 242, 250)
COLOR_TEXT_MUTED = (155, 165, 190)
COLOR_ACCENT = (100, 200, 255)
COLOR_WIN = (75, 220, 130)
COLOR_LOSE = (245, 85, 85)
