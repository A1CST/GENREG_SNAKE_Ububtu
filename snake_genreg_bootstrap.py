#!/usr/bin/env python3
"""
Snake GENREG Bootstrap Training Script

Vision-based snake game where the snake learns to survive through
evolutionary neural networks. The snake receives NO direct reward
for eating food - it must discover that food restores energy,
which enables more steps.

Usage:
    python snake_genreg_bootstrap.py              # With visualization
    python snake_genreg_bootstrap.py --headless   # Fast training mode
"""

import argparse
import random
import time
import os
from pathlib import Path

import snake_config as cfg
from snake_env import SnakeEnv
from genreg_genome import GENREGGenome, GENREGPopulation
from genreg_controller import GENREGController, BatchedController, TORCH_AVAILABLE, DEVICE
from genreg_proteins import (
    SensorProtein, TrendProtein, IntegratorProtein,
    TrustModifierProtein, run_protein_cascade
)
from genreg_checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint

# Try to import torch for GPU acceleration
try:
    import torch
    import numpy as np
except ImportError:
    torch = None
    import numpy as np


def create_snake_proteins():
    """
    Create protein template for Snake.

    Proteins process the energy and step signals, but the main
    neural network handles the visual input directly.
    """
    proteins = []

    # Sensor for energy (homeostatic signal)
    energy_sensor = SensorProtein("energy")
    energy_sensor.bind_inputs(["energy"])
    proteins.append(energy_sensor)

    # Sensor for step count
    step_sensor = SensorProtein("steps")
    step_sensor.bind_inputs(["steps"])
    proteins.append(step_sensor)

    # Trend detector for energy (is it increasing or decreasing?)
    energy_trend = TrendProtein("energy_trend")
    energy_trend.bind_inputs(["energy"])
    proteins.append(energy_trend)

    # Integrator for step progress
    step_integrator = IntegratorProtein("step_progress")
    step_integrator.bind_inputs(["steps"])
    proteins.append(step_integrator)

    # Trust modifier for energy maintenance
    # Positive trust when energy is high, negative when low
    energy_trust = TrustModifierProtein("energy_trust_mod")
    energy_trust.bind_inputs(["energy"])
    energy_trust.params["gain"] = 0.01  # Small contribution
    proteins.append(energy_trust)

    return proteins


def calculate_trust_delta(current_step, max_steps_record, beat_max):
    """
    Calculate adaptive trust delta based on step progress.

    The closer the snake gets to the max_steps record, the smaller
    the penalty. If it beats the record, it gets a positive bonus.

    Args:
        current_step: Current step count this game
        max_steps_record: Best steps achieved so far
        beat_max: True if just beat the record

    Returns:
        trust_delta: Trust change for this step
    """
    if beat_max:
        return cfg.MAX_STEPS_BONUS  # +10.0 positive reward!

    # Adaptive penalty: scales from 1.0 (at step 0) to 0.1 (near max)
    progress = current_step / max(max_steps_record, 1)
    penalty_multiplier = max(cfg.ADAPTIVE_PENALTY_MIN, 1.0 - progress * 0.9)

    return cfg.BASE_STEP_PENALTY * penalty_multiplier


def run_training(args):
    """Main training loop."""

    print("=" * 60)
    print("SNAKE GENREG TRAINING")
    print("=" * 60)
    print(f"Mode: {'Headless (fast)' if args.headless else 'Visual (pygame)'}")
    print(f"Population size: {cfg.POPULATION_SIZE}")
    print(f"Input size: {cfg.INPUT_SIZE} (100x100 RGB + energy + steps)")
    print(f"Hidden size: {cfg.HIDDEN_SIZE}")
    print(f"Output size: {cfg.OUTPUT_SIZE} (UP, DOWN, LEFT, RIGHT)")
    print(f"Device: {DEVICE if TORCH_AVAILABLE else 'CPU (no PyTorch)'}")
    print("=" * 60)

    # Initialize environment
    env = SnakeEnv(headless=args.headless)

    # Create protein template
    template_proteins = create_snake_proteins()

    # Check for existing checkpoint
    checkpoint_dir = cfg.CHECKPOINT_DIR
    latest_checkpoint = get_latest_checkpoint(checkpoint_dir)

    if latest_checkpoint and not args.fresh:
        print(f"\n[CHECKPOINT] Loading from: {latest_checkpoint}")
        population, generation, loaded_proteins, extra = load_checkpoint(latest_checkpoint)
        max_steps_record = extra.get("max_steps_record", 0) if extra else 0
        print(f"[CHECKPOINT] Resumed at generation {generation}, max_steps: {max_steps_record}")
    else:
        print("\n[INIT] Creating fresh population...")
        # Create population
        # GENREGPopulation(template_proteins, input_size, hidden_size, output_size, size, mutation_rate)
        population = GENREGPopulation(
            template_proteins=template_proteins,
            input_size=cfg.INPUT_SIZE,
            hidden_size=cfg.HIDDEN_SIZE,
            output_size=cfg.OUTPUT_SIZE,
            size=cfg.POPULATION_SIZE
        )
        generation = 0
        max_steps_record = 1  # Start at 1 to avoid division by zero

    # Create batched controller for GPU acceleration
    batched_controller = None
    if TORCH_AVAILABLE and DEVICE and args.headless:
        try:
            all_controllers = [g.controller for g in population.genomes]
            batched_controller = BatchedController(all_controllers, device=DEVICE)
            print(f"[GPU] BatchedController initialized on {DEVICE}")
        except Exception as e:
            print(f"[WARNING] Could not create BatchedController: {e}")
            batched_controller = None

    # Statistics tracking
    stats_history = []
    running = True

    print("\n[TRAINING] Starting training loop...")
    print("Press Ctrl+C to stop and save checkpoint\n")

    try:
        while running:
            gen_start_time = time.time()

            # Track statistics for this generation
            gen_steps = []
            gen_food = []
            gen_causes = {"wall": 0, "self": 0, "energy": 0}

            # Reset trust for all genomes
            for genome in population.genomes:
                genome.trust = 0.0
                genome.step_count = 0
                genome.food_eaten = 0

            # Evaluate each genome
            for genome_idx, genome in enumerate(population.genomes):
                env.reset()
                done = False
                steps_this_game = 0
                beat_record_this_game = False

                while not done:
                    # Get observation
                    obs = env.get_observation(max_steps_record=max_steps_record)

                    # Get action from neural network
                    action = genome.controller.forward(obs)

                    # Execute action
                    done, info = env.step(action)
                    steps_this_game = info["steps"]

                    # Check if beating record
                    if steps_this_game > max_steps_record and not beat_record_this_game:
                        beat_record_this_game = True
                        # Apply bonus trust for beating record
                        genome.trust += cfg.MAX_STEPS_BONUS
                        # Update record
                        max_steps_record = steps_this_game

                    # Apply adaptive step penalty (gets smaller near max)
                    trust_delta = calculate_trust_delta(
                        steps_this_game,
                        max_steps_record,
                        beat_max=False  # Already handled above
                    )
                    genome.trust += trust_delta

                    # Optional protein processing for additional trust modulation
                    signals = {
                        "energy": env.energy / max(env.energy_cap, 1),
                        "steps": steps_this_game / max(max_steps_record, 1)
                    }
                    _, protein_trust = run_protein_cascade(genome.proteins, signals)
                    genome.trust += protein_trust * 0.1  # Small protein contribution

                    # Render if not headless
                    if not args.headless:
                        env.render()

                # Game over - record stats
                genome.step_count = steps_this_game
                genome.food_eaten = info["food_eaten"]
                gen_steps.append(steps_this_game)
                gen_food.append(info["food_eaten"])
                gen_causes[info["cause"]] += 1

            # Generation statistics
            gen_time = time.time() - gen_start_time
            avg_steps = sum(gen_steps) / len(gen_steps)
            max_steps = max(gen_steps)
            avg_food = sum(gen_food) / len(gen_food)
            best_trust = max(g.trust for g in population.genomes)

            # Log progress
            print(f"Gen {generation:5d} | "
                  f"Avg: {avg_steps:6.1f} | Max: {max_steps:5d} | Record: {max_steps_record:5d} | "
                  f"Food: {avg_food:4.1f} | Best Trust: {best_trust:8.2f} | "
                  f"Deaths: W{gen_causes['wall']:2d} S{gen_causes['self']:2d} E{gen_causes['energy']:2d} | "
                  f"Time: {gen_time:5.2f}s")

            # Save statistics
            stats_history.append({
                "generation": generation,
                "avg_steps": avg_steps,
                "max_steps": max_steps,
                "max_steps_record": max_steps_record,
                "avg_food": avg_food,
                "best_trust": best_trust,
                "causes": gen_causes.copy(),
                "time": gen_time
            })

            # Evolution
            population.evolve()

            # Sync batched controller after evolution
            if batched_controller is not None:
                all_controllers = [g.controller for g in population.genomes]
                batched_controller.sync_from_controllers(all_controllers)

            # Save checkpoint periodically
            if generation > 0 and generation % cfg.CHECKPOINT_INTERVAL == 0:
                extra_data = {"max_steps_record": max_steps_record}
                save_checkpoint(
                    population, generation, template_proteins,
                    checkpoint_dir=checkpoint_dir,
                    phase_manager_state=extra_data
                )
                print(f"[CHECKPOINT] Saved at generation {generation}")

            generation += 1

    except KeyboardInterrupt:
        print("\n\n[INTERRUPT] Training stopped by user")

    # Final checkpoint
    print("\n[SAVING] Final checkpoint...")
    extra_data = {"max_steps_record": max_steps_record}
    save_checkpoint(
        population, generation, template_proteins,
        checkpoint_dir=checkpoint_dir,
        phase_manager_state=extra_data
    )
    print(f"[SAVED] Final checkpoint at generation {generation}")

    # Print final statistics
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Generations trained: {generation}")
    print(f"Max steps record: {max_steps_record}")
    if stats_history:
        final_avg = stats_history[-1]["avg_steps"]
        print(f"Final average steps: {final_avg:.1f}")

    # Close environment
    env.close()


def watch_best(args):
    """Watch the best genome play (visualization mode)."""
    print("=" * 60)
    print("WATCH BEST GENOME")
    print("=" * 60)

    # Load checkpoint
    checkpoint_dir = cfg.CHECKPOINT_DIR
    latest_checkpoint = get_latest_checkpoint(checkpoint_dir)

    if not latest_checkpoint:
        print("[ERROR] No checkpoint found! Train first.")
        return

    print(f"[LOADING] {latest_checkpoint}")
    population, generation, _, extra = load_checkpoint(latest_checkpoint)
    max_steps_record = extra.get("max_steps_record", 1) if extra else 1

    # Get best genome
    best_genome = max(population.genomes, key=lambda g: g.trust)
    print(f"[LOADED] Generation {generation}, Record: {max_steps_record} steps")

    # Create environment with visualization
    env = SnakeEnv(headless=False)

    print("\n[PLAYING] Press Ctrl+C to stop\n")

    try:
        games_played = 0
        while True:
            env.reset()
            done = False

            while not done:
                obs = env.get_observation(max_steps_record=max_steps_record)
                action = best_genome.controller.forward(obs)
                done, info = env.step(action)
                env.render()

            games_played += 1
            print(f"Game {games_played}: {info['steps']} steps, {info['food_eaten']} food, died: {info['cause']}")

            # Brief pause between games
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[STOPPED]")

    env.close()


def main():
    parser = argparse.ArgumentParser(description="Snake GENREG Training")
    parser.add_argument("--headless", action="store_true",
                       help="Run without pygame rendering (faster training)")
    parser.add_argument("--fresh", action="store_true",
                       help="Start fresh, ignore existing checkpoints")
    parser.add_argument("--watch", action="store_true",
                       help="Watch the best genome play (requires existing checkpoint)")

    args = parser.parse_args()

    if args.watch:
        watch_best(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
