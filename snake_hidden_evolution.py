#!/usr/bin/env python3
"""
Snake Hidden Layer Evolution Tracking

Compares hidden layer activations across multiple generations
to visualize how representations evolve during training.

Usage:
    python snake_hidden_evolution.py

Output:
    visualizations/snake_hidden_evolution.png
    visualizations/snake_hidden_evolution.json
"""

import os
import sys
import json
import pickle
import random
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import snake_config as cfg
from snake_env import SnakeEnv

try:
    import matplotlib.pyplot as plt
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False


def list_checkpoints(checkpoint_dir):
    """List all checkpoints sorted by generation."""
    checkpoints = []

    if not os.path.exists(checkpoint_dir):
        return checkpoints

    for f in os.listdir(checkpoint_dir):
        if f.startswith("checkpoint_gen_") and f.endswith(".pkl"):
            path = os.path.join(checkpoint_dir, f)
            # Extract generation number
            try:
                gen_str = f.replace("checkpoint_gen_", "").replace(".pkl", "")
                gen_num = int(gen_str)
                checkpoints.append((gen_num, path))
            except ValueError:
                continue

    checkpoints.sort(key=lambda x: x[0])
    return checkpoints


def load_controller_weights(checkpoint_path):
    """Load controller weights from a checkpoint."""
    with open(checkpoint_path, 'rb') as f:
        data = pickle.load(f)

    # Get best genome
    genomes = data.get('genomes', [])
    if not genomes:
        return None, None

    # Find best by trust
    best_genome = None
    best_trust = float('-inf')

    for genome_data in genomes:
        trust = genome_data.get('trust', 0)
        if trust > best_trust:
            best_trust = trust
            best_genome = genome_data

    if best_genome is None:
        return None, None

    controller = best_genome.get('controller', {})

    w1 = np.array(controller.get('w1', []))
    b1 = np.array(controller.get('b1', []))

    return w1, b1


def generate_test_states(env, n_states=100):
    """Generate consistent test states for comparison."""
    random.seed(42)  # Fixed seed for consistency

    states = []
    env.reset()

    while len(states) < n_states:
        obs = env.get_observation(max_steps_record=100)
        states.append(obs)

        action = random.randint(0, 3)
        done, _ = env.step(action)

        if done:
            env.reset()

    return states


def compute_activation_stats(states, w1, b1):
    """Compute activation statistics for a set of states."""
    activations = []

    for state in states:
        x = np.array(state)
        hidden = np.tanh(w1 @ x + b1)
        activations.append(hidden)

    activations = np.array(activations)

    stats = {
        'mean_activation': float(np.mean(activations)),
        'mean_abs_activation': float(np.mean(np.abs(activations))),
        'std_activation': float(np.std(activations)),
        'active_neurons': int(np.sum(np.mean(np.abs(activations), axis=0) > 0.1)),
        'very_active_neurons': int(np.sum(np.mean(np.abs(activations), axis=0) > 0.3)),
        'sparsity': float(np.mean(np.abs(activations) < 0.1)),
    }

    return stats, activations


def create_evolution_plot(evolution_data, output_path):
    """Create visualization of how activations evolve."""

    generations = [d['generation'] for d in evolution_data]
    mean_abs = [d['mean_abs_activation'] for d in evolution_data]
    active = [d['active_neurons'] for d in evolution_data]
    sparsity = [d['sparsity'] for d in evolution_data]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle('Snake Hidden Layer Evolution Across Generations',
                 fontsize=14, fontweight='bold')

    # Mean |Activation|
    ax1 = axes[0, 0]
    ax1.plot(generations, mean_abs, 'b-o', markersize=4)
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Mean |Activation|')
    ax1.set_title('Average Activation Magnitude')
    ax1.grid(True, alpha=0.3)

    # Active Neurons
    ax2 = axes[0, 1]
    ax2.plot(generations, active, 'g-o', markersize=4)
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Active Neurons (>0.1)')
    ax2.set_title('Number of Active Hidden Neurons')
    ax2.grid(True, alpha=0.3)

    # Sparsity
    ax3 = axes[1, 0]
    ax3.plot(generations, sparsity, 'r-o', markersize=4)
    ax3.set_xlabel('Generation')
    ax3.set_ylabel('Sparsity (fraction < 0.1)')
    ax3.set_title('Activation Sparsity')
    ax3.grid(True, alpha=0.3)

    # Trust/performance (if available)
    ax4 = axes[1, 1]
    if 'best_trust' in evolution_data[0]:
        trusts = [d.get('best_trust', 0) for d in evolution_data]
        ax4.plot(generations, trusts, 'm-o', markersize=4)
        ax4.set_xlabel('Generation')
        ax4.set_ylabel('Best Trust')
        ax4.set_title('Best Genome Trust Over Time')
    else:
        # Just show std deviation
        stds = [d['std_activation'] for d in evolution_data]
        ax4.plot(generations, stds, 'c-o', markersize=4)
        ax4.set_xlabel('Generation')
        ax4.set_ylabel('Std Deviation')
        ax4.set_title('Activation Variance')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved plot to: {output_path}")

    plt.show()
    return fig


def main():
    print("\n" + "=" * 60)
    print("SNAKE HIDDEN LAYER EVOLUTION TRACKING")
    print("=" * 60)

    # List checkpoints
    checkpoints = list_checkpoints(cfg.CHECKPOINT_DIR)

    if len(checkpoints) < 2:
        print(f"Need at least 2 checkpoints in {cfg.CHECKPOINT_DIR}")
        print("Train for more generations first!")
        return

    print(f"\nFound {len(checkpoints)} checkpoints")

    # Select checkpoints to analyze (sample if too many)
    max_checkpoints = 20
    if len(checkpoints) > max_checkpoints:
        # Sample evenly
        indices = np.linspace(0, len(checkpoints) - 1, max_checkpoints).astype(int)
        selected = [checkpoints[i] for i in indices]
    else:
        selected = checkpoints

    print(f"Analyzing {len(selected)} checkpoints")

    # Generate test states
    env = SnakeEnv(headless=True)
    test_states = generate_test_states(env, n_states=100)
    print(f"Generated {len(test_states)} test states")

    # Analyze each checkpoint
    evolution_data = []

    for gen_num, cp_path in selected:
        print(f"  Processing generation {gen_num}...")

        w1, b1 = load_controller_weights(cp_path)
        if w1 is None:
            print(f"    [WARNING] Could not load weights from {cp_path}")
            continue

        stats, _ = compute_activation_stats(test_states, w1, b1)
        stats['generation'] = gen_num

        evolution_data.append(stats)

    if len(evolution_data) < 2:
        print("Not enough valid checkpoints to analyze")
        return

    print(f"\nAnalyzed {len(evolution_data)} generations")

    # Save JSON data
    json_path = "visualizations/snake_hidden_evolution.json"
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'n_test_states': len(test_states),
            'evolution': evolution_data
        }, f, indent=2)
    print(f"Saved data to: {json_path}")

    # Create visualization
    if VIZ_AVAILABLE:
        output_path = "visualizations/snake_hidden_evolution.png"
        create_evolution_plot(evolution_data, output_path)
    else:
        print("[WARNING] matplotlib not available for visualization")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    # Print summary
    if evolution_data:
        first = evolution_data[0]
        last = evolution_data[-1]

        print(f"\nEvolution Summary (Gen {first['generation']} -> Gen {last['generation']}):")
        print(f"  Mean |Activation|: {first['mean_abs_activation']:.4f} -> {last['mean_abs_activation']:.4f}")
        print(f"  Active neurons:    {first['active_neurons']} -> {last['active_neurons']}")
        print(f"  Sparsity:          {first['sparsity']:.4f} -> {last['sparsity']:.4f}")


if __name__ == "__main__":
    main()
