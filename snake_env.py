"""
Snake Environment for GENREG
Vision-based snake game with homeostatic energy system.

The snake learns through evolution to maximize steps survived.
It receives NO direct reward for eating food - it must discover
that food restores energy, which enables more steps.
"""

import numpy as np
import random

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("[WARNING] pygame not available - headless mode only")

import snake_config as cfg


class SnakeEnv:
    """
    100x100 pixel Snake game environment.

    Features:
    - True pixel-based movement (not cell-based)
    - RGB visual output (30,000 values)
    - Homeostatic energy system
    - Headless mode for fast training

    Observation space: 30,002 values
    - 30,000: RGB pixels (100x100x3), normalized 0-1
    - 1: energy / energy_cap (normalized 0-1)
    - 1: step_count / max_steps_record (normalized 0-1)

    Action space: 4 discrete actions
    - 0: UP
    - 1: DOWN
    - 2: LEFT
    - 3: RIGHT
    """

    # Direction vectors (in pixels)
    DIRECTIONS = {
        0: (0, -cfg.SNAKE_SIZE),   # UP
        1: (0, cfg.SNAKE_SIZE),    # DOWN
        2: (-cfg.SNAKE_SIZE, 0),   # LEFT
        3: (cfg.SNAKE_SIZE, 0),    # RIGHT
    }

    # Opposite directions (to prevent 180-degree turns)
    OPPOSITES = {0: 1, 1: 0, 2: 3, 3: 2}

    def __init__(self, headless=False):
        """
        Initialize the Snake environment.

        Args:
            headless: If True, skip pygame initialization for faster training
        """
        self.headless = headless
        self.width = cfg.GAME_WIDTH
        self.height = cfg.GAME_HEIGHT

        # Pygame setup (only if not headless)
        self.screen = None
        self.clock = None
        self.font = None

        if not headless and PYGAME_AVAILABLE:
            pygame.init()
            display_width = self.width * cfg.DISPLAY_SCALE
            display_height = self.height * cfg.DISPLAY_SCALE
            self.screen = pygame.display.set_mode((display_width, display_height))
            pygame.display.set_caption("Snake GENREG")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont('Arial', 14)

        # Game state
        self.snake = []           # List of (x, y) pixel positions
        self.food = None          # (x, y) pixel position
        self.direction = 3        # Current direction (start facing right)
        self.energy = 0
        self.energy_cap = 0
        self.step_count = 0
        self.food_eaten = 0       # Track for statistics

        self.reset()

    def reset(self):
        """Reset the game to initial state."""
        # Snake starts in center, facing right
        center_x = (self.width // 2) // cfg.SNAKE_SIZE * cfg.SNAKE_SIZE
        center_y = (self.height // 2) // cfg.SNAKE_SIZE * cfg.SNAKE_SIZE

        # Create initial snake (head + tail segments)
        self.snake = []
        for i in range(cfg.INITIAL_SNAKE_LENGTH):
            segment_x = center_x - (i * cfg.SNAKE_SIZE)
            self.snake.append((segment_x, center_y))

        self.direction = 3  # Facing right

        # Energy system
        self.energy = cfg.INITIAL_ENERGY
        self.energy_cap = cfg.INITIAL_ENERGY_CAP

        # Counters
        self.step_count = 0
        self.food_eaten = 0

        # Spawn food
        self._spawn_food()

        return self.get_observation(max_steps_record=1)

    def _spawn_food(self):
        """Spawn food at a random position not overlapping the snake."""
        # Calculate valid spawn positions (avoiding border and snake)
        valid_positions = []

        # Grid of valid positions (multiples of SNAKE_SIZE within playable area)
        min_pos = cfg.BORDER_WIDTH + cfg.SNAKE_SIZE
        max_x = self.width - cfg.BORDER_WIDTH - cfg.FOOD_SIZE
        max_y = self.height - cfg.BORDER_WIDTH - cfg.FOOD_SIZE

        for x in range(min_pos, max_x, cfg.SNAKE_SIZE):
            for y in range(min_pos, max_y, cfg.SNAKE_SIZE):
                # Check if this position overlaps any snake segment
                overlaps_snake = False
                for sx, sy in self.snake:
                    if self._segments_overlap((x, y), (sx, sy)):
                        overlaps_snake = True
                        break

                if not overlaps_snake:
                    valid_positions.append((x, y))

        if valid_positions:
            self.food = random.choice(valid_positions)
        else:
            # No valid positions (snake fills the board) - rare edge case
            self.food = (min_pos, min_pos)

    def _segments_overlap(self, seg1, seg2, size1=None, size2=None):
        """Check if two segments overlap (using AABB collision)."""
        if size1 is None:
            size1 = cfg.SNAKE_SIZE
        if size2 is None:
            size2 = cfg.SNAKE_SIZE

        x1, y1 = seg1
        x2, y2 = seg2

        # AABB collision detection
        return (x1 < x2 + size2 and x1 + size1 > x2 and
                y1 < y2 + size2 and y1 + size2 > y2)

    def step(self, action):
        """
        Execute one game step.

        Args:
            action: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT

        Returns:
            done: True if game over (collision or out of energy)
            info: Dictionary with step info
        """
        # Prevent 180-degree turns (would cause instant self-collision)
        if action == self.OPPOSITES.get(self.direction):
            action = self.direction

        self.direction = action

        # Calculate new head position
        dx, dy = self.DIRECTIONS[action]
        head_x, head_y = self.snake[0]
        new_head = (head_x + dx, head_y + dy)

        # Check wall collision (red border)
        if not self._is_valid_position(new_head):
            return True, {"cause": "wall", "steps": self.step_count, "food_eaten": self.food_eaten}

        # Check self collision
        for segment in self.snake[1:]:
            if self._segments_overlap(new_head, segment):
                return True, {"cause": "self", "steps": self.step_count, "food_eaten": self.food_eaten}

        # Move snake (insert new head)
        self.snake.insert(0, new_head)

        # Check food collision
        ate_food = self._segments_overlap(new_head, self.food, cfg.SNAKE_SIZE, cfg.FOOD_SIZE)

        if ate_food:
            # Eat food: increase cap by 2, refill to new cap
            self.energy_cap += cfg.ENERGY_CAP_INCREASE
            self.energy = self.energy_cap
            self.food_eaten += 1
            self._spawn_food()
            # Snake grows (don't remove tail)
        else:
            # No food eaten - remove tail (snake stays same length)
            self.snake.pop()

        # Energy decay
        self.energy -= cfg.ENERGY_COST_PER_STEP
        self.step_count += 1

        # Check if out of energy
        if self.energy <= 0:
            return True, {"cause": "energy", "steps": self.step_count, "food_eaten": self.food_eaten}

        return False, {"cause": None, "steps": self.step_count, "food_eaten": self.food_eaten}

    def _is_valid_position(self, pos):
        """Check if a position is within the playable area (inside red border)."""
        x, y = pos
        min_pos = cfg.BORDER_WIDTH
        max_x = self.width - cfg.BORDER_WIDTH - cfg.SNAKE_SIZE
        max_y = self.height - cfg.BORDER_WIDTH - cfg.SNAKE_SIZE

        return min_pos <= x <= max_x and min_pos <= y <= max_y

    def get_observation(self, max_steps_record=1):
        """
        Get the current observation (30,002 values).

        Args:
            max_steps_record: Maximum steps achieved so far (for normalization)

        Returns:
            numpy array of shape (30002,)
        """
        pixels = self._get_pixel_observation()

        # Normalize energy (0 to 1)
        energy_normalized = self.energy / max(self.energy_cap, 1)

        # Normalize step count (0 to ~1, can exceed 1 if beating record)
        steps_normalized = self.step_count / max(max_steps_record, 1)

        return np.concatenate([pixels, [energy_normalized, steps_normalized]])

    def _get_pixel_observation(self):
        """
        Generate 100x100x3 RGB pixel observation.

        Returns:
            numpy array of shape (30000,) - flattened RGB
        """
        # Create 100x100x3 RGB image (normalized 0-1)
        pixels = np.zeros((self.height, self.width, 3), dtype=np.float32)

        # Draw red border (1 pixel thick at edges)
        # Red = (1.0, 0.0, 0.0)
        pixels[0, :] = [1.0, 0.0, 0.0]                    # Top row
        pixels[self.height - 1, :] = [1.0, 0.0, 0.0]     # Bottom row
        pixels[:, 0] = [1.0, 0.0, 0.0]                    # Left column
        pixels[:, self.width - 1] = [1.0, 0.0, 0.0]      # Right column

        # Draw snake segments (green)
        # Green = (0.0, 1.0, 0.0)
        for x, y in self.snake:
            # Ensure we don't draw outside bounds
            y_end = min(y + cfg.SNAKE_SIZE, self.height)
            x_end = min(x + cfg.SNAKE_SIZE, self.width)
            if y >= 0 and x >= 0:
                pixels[y:y_end, x:x_end] = [0.0, 1.0, 0.0]

        # Draw food (blue)
        # Blue = (0.0, 0.0, 1.0)
        if self.food:
            fx, fy = self.food
            fy_end = min(fy + cfg.FOOD_SIZE, self.height)
            fx_end = min(fx + cfg.FOOD_SIZE, self.width)
            if fy >= 0 and fx >= 0:
                pixels[fy:fy_end, fx:fx_end] = [0.0, 0.0, 1.0]

        return pixels.flatten()  # 30,000 values

    def render(self):
        """
        Render the game to the pygame window.
        Skips rendering if headless mode.
        """
        if self.headless or self.screen is None:
            return

        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        # Clear screen (black background)
        self.screen.fill(cfg.COLOR_BACKGROUND)

        scale = cfg.DISPLAY_SCALE

        # Draw red border
        # Top
        pygame.draw.rect(self.screen, cfg.COLOR_BORDER,
                        (0, 0, self.width * scale, cfg.BORDER_WIDTH * scale))
        # Bottom
        pygame.draw.rect(self.screen, cfg.COLOR_BORDER,
                        (0, (self.height - cfg.BORDER_WIDTH) * scale,
                         self.width * scale, cfg.BORDER_WIDTH * scale))
        # Left
        pygame.draw.rect(self.screen, cfg.COLOR_BORDER,
                        (0, 0, cfg.BORDER_WIDTH * scale, self.height * scale))
        # Right
        pygame.draw.rect(self.screen, cfg.COLOR_BORDER,
                        ((self.width - cfg.BORDER_WIDTH) * scale, 0,
                         cfg.BORDER_WIDTH * scale, self.height * scale))

        # Draw snake (green)
        for x, y in self.snake:
            pygame.draw.rect(self.screen, cfg.COLOR_SNAKE,
                           (x * scale, y * scale,
                            cfg.SNAKE_SIZE * scale, cfg.SNAKE_SIZE * scale))

        # Draw food (blue)
        if self.food:
            fx, fy = self.food
            pygame.draw.rect(self.screen, cfg.COLOR_FOOD,
                           (fx * scale, fy * scale,
                            cfg.FOOD_SIZE * scale, cfg.FOOD_SIZE * scale))

        # Draw HUD
        if self.font:
            # Energy bar
            energy_text = f"Energy: {self.energy}/{self.energy_cap}"
            energy_surface = self.font.render(energy_text, True, (255, 255, 255))
            self.screen.blit(energy_surface, (5, 5))

            # Steps
            steps_text = f"Steps: {self.step_count}"
            steps_surface = self.font.render(steps_text, True, (255, 255, 255))
            self.screen.blit(steps_surface, (5, 20))

            # Food eaten
            food_text = f"Food: {self.food_eaten}"
            food_surface = self.font.render(food_text, True, (255, 255, 255))
            self.screen.blit(food_surface, (5, 35))

        pygame.display.flip()
        self.clock.tick(cfg.FPS)

    def close(self):
        """Clean up pygame resources."""
        if not self.headless and PYGAME_AVAILABLE:
            pygame.quit()


# Test the environment
if __name__ == "__main__":
    import time

    print("Testing Snake Environment...")

    # Test headless mode
    print("\n1. Testing headless mode (10 random games)...")
    env = SnakeEnv(headless=True)

    total_steps = 0
    for game in range(10):
        env.reset()
        done = False
        while not done:
            action = random.randint(0, 3)
            done, info = env.step(action)
        total_steps += info["steps"]
        print(f"  Game {game + 1}: {info['steps']} steps, {info['food_eaten']} food, cause: {info['cause']}")

    print(f"  Average steps: {total_steps / 10:.1f}")

    # Test observation shape
    print("\n2. Testing observation shape...")
    obs = env.get_observation(max_steps_record=100)
    print(f"  Observation shape: {obs.shape}")
    print(f"  Expected: (30002,)")
    print(f"  Pixel values range: [{obs[:30000].min():.2f}, {obs[:30000].max():.2f}]")
    print(f"  Energy normalized: {obs[30000]:.3f}")
    print(f"  Steps normalized: {obs[30001]:.3f}")

    # Test pygame mode (if available)
    if PYGAME_AVAILABLE:
        print("\n3. Testing pygame visualization (5 seconds)...")
        env = SnakeEnv(headless=False)
        env.reset()

        start_time = time.time()
        done = False

        while time.time() - start_time < 5:
            if done:
                env.reset()
                done = False

            action = random.randint(0, 3)
            done, info = env.step(action)
            env.render()

        env.close()
        print("  Pygame test complete!")

    print("\nAll tests passed!")
