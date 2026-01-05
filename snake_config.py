# Snake GENREG Configuration
# Vision-based snake game with homeostatic energy system

# =============================================================================
# GAME DIMENSIONS
# =============================================================================
GAME_WIDTH = 100          # Pixel width (true 100x100 pixel game)
GAME_HEIGHT = 100         # Pixel height
NUM_CHANNELS = 3          # RGB color
INPUT_SIZE = GAME_WIDTH * GAME_HEIGHT * NUM_CHANNELS + 2  # 30,000 RGB + energy + steps = 30,002

# =============================================================================
# NEURAL NETWORK
# =============================================================================
HIDDEN_SIZE = 64         # Hidden layer neurons (larger for 30k inputs)
OUTPUT_SIZE = 4           # Actions: UP, DOWN, LEFT, RIGHT

# Weight initialization ranges
WEIGHT_INIT_RANGE = (-0.5, 0.5)
BIAS_INIT_RANGE = (-0.1, 0.1)

# Mutation
MUTATION_SCALE = 0.1      # Standard deviation for Gaussian mutation

# Legacy settings (for compatibility with other modes)
MAX_WORD_LENGTH = 20      # Not used in Snake, but needed by controller methods

# =============================================================================
# POPULATION & EVOLUTION
# =============================================================================
POPULATION_SIZE = 100
SURVIVAL_CUTOFF = 0.5     # Top 20% survive
MUTATION_RATE = 0.08
CHILD_MUTATION_RATE = 0.12
PROTEIN_MUTATION_SCALE = 0.2
TRUST_WEIGHT = 0.7
STABILITY_WEIGHT = 0.3
TRUST_INHERITANCE = 0.5
STABILITY_WINDOW = 5      # Episodes for stability calculation

# Trust clamping
TRUST_CLAMP_MIN = -100000
TRUST_CLAMP_MAX = 100000

# =============================================================================
# SNAKE GAME - ENERGY SYSTEM
# =============================================================================
INITIAL_ENERGY = 25       # Starting energy
INITIAL_ENERGY_CAP = 25   # Starting energy cap
ENERGY_COST_PER_STEP = 1  # Energy lost per step
ENERGY_CAP_INCREASE = 5   # Energy cap increases by 2 when eating food
# Eating food: refills to current cap AND increases cap by 2

# =============================================================================
# SNAKE VISUAL SETTINGS
# =============================================================================
SNAKE_SIZE = 3            # Snake width/height in pixels per segment
FOOD_SIZE = 3             # Food size in pixels
BORDER_WIDTH = 1          # Red border thickness in pixels
INITIAL_SNAKE_LENGTH = 3  # Starting number of segments

# Colors (RGB normalized 0-1 for neural network, 0-255 for pygame)
COLOR_BACKGROUND = (0, 0, 0)        # Black
COLOR_BORDER = (255, 0, 0)          # Red
COLOR_FOOD = (0, 0, 255)            # Blue
COLOR_SNAKE = (0, 255, 0)           # Green

# =============================================================================
# TRUST/FITNESS (ADAPTIVE)
# =============================================================================
# The snake receives NO direct reward for eating food.
# Trust is based ONLY on steps survived and beating max_steps record.
BASE_STEP_PENALTY = -0.01      # Small penalty per step (scales down near max)
MAX_STEPS_BONUS = 10.0         # Bonus for beating max steps record
ADAPTIVE_PENALTY_MIN = 0.1     # Minimum penalty multiplier near max steps

# =============================================================================
# DISPLAY (FOR NON-HEADLESS MODE)
# =============================================================================
DISPLAY_SCALE = 4         # Scale up for visibility (400x400 window)
FPS = 30

# =============================================================================
# CHECKPOINTS
# =============================================================================
CHECKPOINT_INTERVAL = 100  # Save every N generations
CHECKPOINT_DIR = "checkpoints"

# =============================================================================
# GPU SETTINGS
# =============================================================================
DEVICE = "auto"           # "auto", "cuda", "cpu"

# =============================================================================
# PROTEIN PARAMETER BOUNDS (for mutation clamping)
# =============================================================================
PARAM_BOUNDS = {
    "decay": (0.9, 0.9999),
    "momentum": (0.5, 0.99),
    "gain": (0.1, 5.0),
    "scale": (0.1, 5.0),
    "threshold": (-2.0, 2.0),
    "hysteresis": (0.01, 0.5),
}

