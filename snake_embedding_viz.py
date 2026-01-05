#!/usr/bin/env python3
"""
Snake Embedding Visualization

Standalone visualization of how the hidden layer encodes different
visual inputs from the Snake game.

Usage:
    python snake_embedding_viz.py

Output:
    visualizations/snake_embedding_gen{N}.png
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

try:
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False


def generate_varied_states(env, n_states=500):
    """
    Generate a variety of game states by running random games.

    Categories:
    - Early game (step < 10)
    - Mid game (10 <= step < 30)
    - Late game (step >= 30)
    - Low energy (< 10)
    - High energy (>= 20)
    - After eating (just ate food)
    """
    states = []
    categories = []

    print(f"\nGenerating {n_states} varied game states...")

    while len(states) < n_states:
        env.reset()
        done = False
        prev_food_eaten = 0

        while not done and len(states) < n_states:
            obs = env.get_observation(max_steps_record=100)

            # Categorize state
            if env.step_count < 10:
                cat = "early"
            elif env.step_count < 30:
                cat = "mid"
            else:
                cat = "late"

            if env.energy < 10:
                cat = "low_energy"
            elif env.energy >= env.energy_cap - 2:
                cat = "high_energy"

            if env.food_eaten > prev_food_eaten:
                cat = "just_ate"
                prev_food_eaten = env.food_eaten

            states.append(obs)
            categories.append(cat)

            action = random.randint(0, 3)
            done, _ = env.step(action)

    print(f"Generated {len(states)} states")

    # Count categories
    from collections import Counter
    cat_counts = Counter(categories)
    print("Category distribution:")
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat}: {count}")

    return states, categories


def compute_embeddings(states, w1, b1):
    """Compute hidden layer embeddings."""
    embeddings = []

    for state in states:
        x = np.array(state)
        hidden = np.tanh(w1 @ x + b1)
        embeddings.append(hidden)

    return np.array(embeddings)


def create_embedding_viz(embeddings, categories, gen_num, output_path):
    """Create t-SNE visualization of embeddings colored by category."""

    print("\nComputing t-SNE projection...")

    # Run t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    tsne_result = tsne.fit_transform(embeddings)

    # Create color map
    unique_cats = sorted(set(categories))
    cat_to_idx = {cat: i for i, cat in enumerate(unique_cats)}
    cat_indices = np.array([cat_to_idx[c] for c in categories])

    # Color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_cats)))

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot each category
    for cat_idx, cat_name in enumerate(unique_cats):
        mask = cat_indices == cat_idx
        ax.scatter(tsne_result[mask, 0], tsne_result[mask, 1],
                   c=[colors[cat_idx]], label=cat_name,
                   alpha=0.6, s=30, edgecolors='none')

    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title(f'Snake Game State Embeddings (Generation {gen_num})\n'
                 f'{len(embeddings)} samples, {embeddings.shape[1]} hidden neurons',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', title='Game State')

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved to: {output_path}")

    plt.show()
    return fig


def main():
    if not VIZ_AVAILABLE:
        print("ERROR: matplotlib and sklearn required")
        return

    print("\n" + "=" * 60)
    print("SNAKE EMBEDDING VISUALIZATION")
    print("=" * 60)

    # Load checkpoint
    latest = get_latest_checkpoint(cfg.CHECKPOINT_DIR)
    if not latest:
        print("No checkpoint found. Train first!")
        return

    print(f"\nLoading: {latest}")
    population, generation, _, _ = load_checkpoint(latest)

    best_genome = max(population.genomes, key=lambda g: g.trust)
    controller = best_genome.controller

    # Get weights
    if hasattr(controller, '_use_torch') and controller._use_torch:
        w1 = controller.w1.cpu().numpy()
        b1 = controller.b1.cpu().numpy()
    else:
        w1 = np.array(controller.w1)
        b1 = np.array(controller.b1)

    print(f"  Network: {controller.input_size} -> {controller.hidden_size} -> {controller.output_size}")
    print(f"  Trust: {best_genome.trust:.2f}")

    # Generate states
    env = SnakeEnv(headless=True)
    states, categories = generate_varied_states(env, n_states=800)

    # Compute embeddings
    print("\nComputing embeddings...")
    embeddings = compute_embeddings(states, w1, b1)
    print(f"Embedding shape: {embeddings.shape}")

    # Visualize
    output_path = f"visualizations/snake_embedding_gen{generation:05d}.png"
    create_embedding_viz(embeddings, categories, generation, output_path)

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
