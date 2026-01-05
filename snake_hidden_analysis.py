#!/usr/bin/env python3
"""
Snake Hidden Layer Activation Analysis

Visualizes how the neural network's hidden layer represents different
game states (snake positions, food locations, etc.) internally.

Usage:
    python snake_hidden_analysis.py

Output:
    visualizations/snake_hidden_analysis_genXXXXX.png
"""

import os
import sys
import pickle
import random
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import snake_config as cfg
from snake_env import SnakeEnv
from genreg_checkpoint import load_checkpoint, get_latest_checkpoint

# Import visualization libraries
try:
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False
    print("[WARNING] matplotlib or sklearn not available")


def collect_game_states(env, n_games=10, max_steps=200):
    """
    Collect observations from random gameplay.

    Returns:
        observations: list of (obs, step, energy, food_eaten)
    """
    print(f"\nCollecting game states from {n_games} games...")

    observations = []

    for game in range(n_games):
        env.reset()
        done = False
        step = 0

        while not done and step < max_steps:
            # Get observation
            obs = env.get_observation(max_steps_record=100)

            # Store observation with metadata
            observations.append({
                'obs': obs,
                'step': step,
                'energy': env.energy,
                'energy_cap': env.energy_cap,
                'food_eaten': env.food_eaten,
                'snake_length': len(env.snake)
            })

            # Random action
            action = random.randint(0, 3)
            done, info = env.step(action)
            step += 1

        if (game + 1) % 5 == 0:
            print(f"  Completed {game + 1}/{n_games} games")

    print(f"Collected {len(observations)} observations")
    return observations


def compute_hidden_activations(observations, controller):
    """
    Compute hidden layer activations for all observations.

    hidden = tanh(input @ w1.T + b1)

    Returns:
        activations: numpy array of shape (n_samples, hidden_size)
        metadata: list of metadata dicts
    """
    w1 = controller['w1']
    b1 = controller['b1']

    activations = []
    metadata = []

    print(f"\nComputing hidden activations for {len(observations)} observations...")

    for i, obs_data in enumerate(observations):
        # Forward pass through first layer
        x = np.array(obs_data['obs'])
        hidden = np.tanh(w1 @ x + b1)

        activations.append(hidden)
        metadata.append({
            'step': obs_data['step'],
            'energy': obs_data['energy'],
            'energy_cap': obs_data['energy_cap'],
            'food_eaten': obs_data['food_eaten'],
            'snake_length': obs_data['snake_length']
        })

        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(observations)} observations...")

    activations = np.array(activations)
    print(f"Activation matrix shape: {activations.shape}")

    return activations, metadata


def create_visualization(activations, metadata, controller_info, output_path):
    """Create 4-panel visualization of hidden activations."""
    n_samples, hidden_size = activations.shape

    # Extract metadata arrays
    steps = np.array([m['step'] for m in metadata])
    energies = np.array([m['energy'] for m in metadata])
    food_eaten = np.array([m['food_eaten'] for m in metadata])
    snake_lengths = np.array([m['snake_length'] for m in metadata])

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    gen_num = controller_info.get('generation', 'unknown')
    trust = controller_info.get('trust', 0)
    fig.suptitle(f"Snake Hidden Layer Analysis\n"
                 f"Generation {gen_num} | Trust: {trust:.2f} | "
                 f"{n_samples} samples, {hidden_size} hidden neurons",
                 fontsize=14, fontweight='bold')

    # ========================================
    # TOP LEFT: Hidden Activations by Step
    # ========================================
    ax1 = axes[0, 0]

    # Sort by step
    sorted_indices = np.argsort(steps)
    sorted_activations = activations[sorted_indices]

    # Subsample if too many
    max_display = 500
    if n_samples > max_display:
        step = n_samples // max_display
        display_activations = sorted_activations[::step]
    else:
        display_activations = sorted_activations

    im1 = ax1.imshow(display_activations, aspect='auto', cmap='RdBu_r',
                     vmin=-1, vmax=1)
    ax1.set_xlabel('Hidden Neuron Index')
    ax1.set_ylabel('Sample (sorted by step)')
    ax1.set_title('Hidden Activations Overview', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=ax1, label='Activation (tanh)')

    # ========================================
    # TOP RIGHT: Mean |Activation| by Game Phase
    # ========================================
    ax2 = axes[0, 1]

    # Divide into game phases based on step
    phases = ['Early (0-20)', 'Mid (20-50)', 'Late (50+)']
    phase_labels = np.zeros(n_samples, dtype=int)
    phase_labels[steps < 20] = 0
    phase_labels[(steps >= 20) & (steps < 50)] = 1
    phase_labels[steps >= 50] = 2

    mean_by_phase = np.zeros((3, hidden_size))
    for phase_idx in range(3):
        mask = phase_labels == phase_idx
        if np.sum(mask) > 0:
            mean_by_phase[phase_idx] = np.mean(np.abs(activations[mask]), axis=0)

    im2 = ax2.imshow(mean_by_phase, aspect='auto', cmap='viridis')
    ax2.set_xlabel('Hidden Neuron Index')
    ax2.set_ylabel('Game Phase')
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(phases)
    ax2.set_title('Mean |Activation| by Game Phase', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=ax2, label='Mean |Activation|')

    # ========================================
    # BOTTOM LEFT: t-SNE colored by Energy
    # ========================================
    ax3 = axes[1, 0]

    print("\nComputing t-SNE projection...")

    # Subsample for t-SNE
    max_tsne = 1000
    if n_samples > max_tsne:
        tsne_indices = np.random.choice(n_samples, max_tsne, replace=False)
        tsne_activations = activations[tsne_indices]
        tsne_energies = energies[tsne_indices]
    else:
        tsne_activations = activations
        tsne_energies = energies

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    tsne_result = tsne.fit_transform(tsne_activations)

    scatter = ax3.scatter(tsne_result[:, 0], tsne_result[:, 1],
                          c=tsne_energies, cmap='plasma',
                          alpha=0.6, s=15, edgecolors='none')

    ax3.set_xlabel('t-SNE Dimension 1')
    ax3.set_ylabel('t-SNE Dimension 2')
    ax3.set_title(f't-SNE Projection (colored by energy)\n({len(tsne_activations)} samples)',
                  fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax3, label='Energy')

    # ========================================
    # BOTTOM RIGHT: Neuron Utilization
    # ========================================
    ax4 = axes[1, 1]

    mean_abs_per_neuron = np.mean(np.abs(activations), axis=0)
    std_per_neuron = np.std(activations, axis=0)

    neuron_indices = np.arange(hidden_size)
    bars = ax4.bar(neuron_indices, mean_abs_per_neuron,
                   color='steelblue', alpha=0.7)
    ax4.errorbar(neuron_indices, mean_abs_per_neuron, yerr=std_per_neuron,
                 fmt='none', color='darkblue', alpha=0.5, capsize=1)

    avg_utilization = np.mean(mean_abs_per_neuron)
    ax4.axhline(y=avg_utilization, color='red', linestyle='--',
                alpha=0.7, label=f'Average ({avg_utilization:.3f})')

    ax4.set_xlabel('Hidden Neuron Index')
    ax4.set_ylabel('Mean |Activation|')
    ax4.set_title('Hidden Neuron Utilization', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper right')
    ax4.set_xlim(-1, hidden_size)

    # Stats
    active_neurons = np.sum(mean_abs_per_neuron > 0.1)
    ax4.text(0.02, 0.95, f'Active neurons (>0.1): {active_neurons}/{hidden_size}',
             transform=ax4.transAxes, fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved visualization to: {output_path}")

    plt.show()
    return fig


def main():
    if not VIZ_AVAILABLE:
        print("ERROR: matplotlib and sklearn are required for visualization")
        return

    print("\n" + "=" * 60)
    print("SNAKE HIDDEN LAYER ACTIVATION ANALYSIS")
    print("=" * 60)

    # Load latest checkpoint
    checkpoint_dir = cfg.CHECKPOINT_DIR
    latest = get_latest_checkpoint(checkpoint_dir)

    if not latest:
        print(f"No checkpoint found in {checkpoint_dir}")
        print("Train the model first with: python snake_genreg_bootstrap.py")
        return

    print(f"\nLoading checkpoint: {latest}")
    population, generation, _, extra = load_checkpoint(latest)

    # Get best genome
    best_genome = max(population.genomes, key=lambda g: g.trust)
    controller = best_genome.controller

    # Extract weights
    if hasattr(controller, '_use_torch') and controller._use_torch:
        w1 = controller.w1.cpu().numpy()
        b1 = controller.b1.cpu().numpy()
        w2 = controller.w2.cpu().numpy()
        b2 = controller.b2.cpu().numpy()
    else:
        w1 = np.array(controller.w1)
        b1 = np.array(controller.b1)
        w2 = np.array(controller.w2)
        b2 = np.array(controller.b2)

    controller_info = {
        'w1': w1,
        'b1': b1,
        'w2': w2,
        'b2': b2,
        'input_size': controller.input_size,
        'hidden_size': controller.hidden_size,
        'output_size': controller.output_size,
        'generation': generation,
        'trust': best_genome.trust
    }

    print(f"  Network: {controller.input_size} -> {controller.hidden_size} -> {controller.output_size}")
    print(f"  Trust: {best_genome.trust:.2f}")

    # Collect game states
    env = SnakeEnv(headless=True)
    observations = collect_game_states(env, n_games=20, max_steps=200)

    # Compute activations
    activations, metadata = compute_hidden_activations(observations, controller_info)

    # Create visualization
    output_path = f"visualizations/snake_hidden_analysis_gen{generation:05d}.png"
    create_visualization(activations, metadata, controller_info, output_path)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
