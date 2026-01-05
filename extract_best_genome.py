# ================================================================
# Extract Best Genome from Checkpoint
# ================================================================
# Standalone script to extract the best genome from a checkpoint
# and save it as an isolated file.
#
# Supports:
#   - Alphabet models (10K pixels or 128-dim VAE)
#   - MNIST models (784 pixels)
#   - Caltech-101 models (16384 pixels)
#   - GRV Blank-Fill models (40K pixels)
#
# Usage:
#   python extract_best_genome.py           # Interactive mode
#   python extract_best_genome.py --watch   # Watch mode (auto-extract new checkpoints)
#   python extract_best_genome.py --watch --interval 60  # Custom poll interval (60s)
#
# Output:
#   best_genomes/best_genome_genXXXXX.pkl
# ================================================================

import os
import sys
import pickle
import time
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from genreg_checkpoint import load_checkpoint, get_latest_checkpoint
import snake_config as cfg


def format_size(size_bytes):
    """Format file size in human-readable format."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def get_model_type(input_size, output_size=None):
    """Determine model type from input size and output size."""
    if input_size == 128:
        return "alphabet-vae"
    elif input_size == 10000:
        return "alphabet-raw"
    elif input_size == 784:
        return "mnist"
    elif input_size == 16384:
        return "caltech-gray"
    elif input_size == 49152:
        return "caltech-rgb"
    elif input_size == 40000:
        # GRV blank-fill model (400x100 pixels)
        return "grv-blankfill"
    elif input_size == 30002:
        # Snake model (100x100x3 RGB + energy + steps)
        return "snake"
    else:
        return f"unknown-{input_size}"


def list_checkpoints():
    """List all checkpoints from alphabet, MNIST, Caltech, GRV, and Snake training."""
    checkpoints = []

    # Check multiple checkpoint directories
    checkpoint_dirs = [
        ("checkpoints_alphabet", "alphabet"),
        ("checkpoints_mnist", "mnist"),
        ("checkpoints_caltech", "caltech"),
        ("checkpoints_visual", "grv"),
        ("checkpoints_visual_gpu", "grv-gpu"),
        ("checkpoints", "snake"),  # Snake checkpoints
    ]

    for base_dir, cp_type in checkpoint_dirs:
        if not os.path.exists(base_dir):
            continue

        for session in os.listdir(base_dir):
            session_path = os.path.join(base_dir, session)
            if os.path.isdir(session_path):
                # Get ALL checkpoints in session
                all_cps = []
                for f in os.listdir(session_path):
                    if f.startswith("checkpoint_gen_") and f.endswith(".pkl"):
                        cp_path = os.path.join(session_path, f)
                        file_size = os.path.getsize(cp_path)
                        all_cps.append((cp_path, file_size))

                if all_cps:
                    # Sort by generation (descending)
                    all_cps.sort(key=lambda x: x[0], reverse=True)
                    latest_path, latest_size = all_cps[0]

                    # Get generation number from filename
                    gen_num = "unknown"
                    try:
                        basename = os.path.basename(latest_path)
                        if "gen_" in basename:
                            gen_num = basename.split("gen_")[1].split(".")[0]
                    except:
                        pass

                    checkpoints.append({
                        'path': latest_path,
                        'size': latest_size,
                        'session': session,
                        'generation': gen_num,
                        'type': cp_type,
                        'all_checkpoints': all_cps
                    })

    # Sort by session name (newest first)
    checkpoints.sort(key=lambda x: x['session'], reverse=True)
    return checkpoints


def select_checkpoint():
    """Interactive checkpoint selection."""
    checkpoints = list_checkpoints()

    if not checkpoints:
        print("No checkpoints found!")
        print("Train a model first with:")
        print("  python genreg_alphabet_bootstrap.py  (alphabet)")
        print("  python genreg_mnist_bootstrap.py     (MNIST)")
        print("  python caltech_genreg_bootstrap.py   (Caltech-101)")
        print("  python GRV.py                        (GRV blank-fill)")
        print("  python GRV_GPU.py                    (GRV GPU accelerated)")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("SELECT CHECKPOINT")
    print("=" * 60)
    print("\nAvailable checkpoints:\n")

    for i, cp in enumerate(checkpoints[:10]):
        size_str = format_size(cp['size'])
        num_cps = len(cp.get('all_checkpoints', []))
        seeded_tag = " [SEEDED]" if "_seeded" in cp['session'] else ""
        print(f"  [{i+1}] {cp['type']}/{cp['session']}{seeded_tag}")
        print(f"       Gen {cp['generation']}, {size_str}, {num_cps} saves")

    print(f"\n  [Enter] Use most recent ({checkpoints[0]['session']})")

    choice = input("\nYour choice: ").strip()

    if choice == "":
        return checkpoints[0]
    elif choice.isdigit() and 1 <= int(choice) <= len(checkpoints):
        return checkpoints[int(choice) - 1]
    else:
        print("Invalid choice, using most recent...")
        return checkpoints[0]


def extract_best_genome(checkpoint_info):
    """Load checkpoint and extract best genome with fallback for corrupted files."""
    all_cps = checkpoint_info.get('all_checkpoints', [(checkpoint_info['path'], checkpoint_info['size'])])

    population = None
    generation = None

    # Try each checkpoint until one loads
    for cp_path, cp_size in all_cps:
        print(f"\nTrying: {os.path.basename(cp_path)} ({format_size(cp_size)})")

        # Skip obviously corrupted files
        if cp_size < 1000:
            print(f"  Skipping - file too small")
            continue

        try:
            population, generation, _, _ = load_checkpoint(cp_path)
            print(f"Loaded generation {generation} with {population.size} genomes")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    if population is None:
        print("\nAll checkpoints failed to load!")
        print("The checkpoint files may be corrupted.")
        sys.exit(1)

    # Find best genome by trust
    best_genome = max(population.genomes, key=lambda g: g.trust)

    # Check if this is from a seeded session
    is_seeded = "_seeded" in checkpoint_info.get('session', '')

    print(f"\nBest genome:")
    print(f"  ID:    {best_genome.id}")
    print(f"  Trust: {best_genome.trust:.2f}")
    if is_seeded:
        print(f"  Source: SEEDED session")

    # Get controller info
    controller = best_genome.controller
    model_type = get_model_type(controller.input_size)
    print(f"  Type:  {model_type}")
    print(f"  Network: {controller.input_size} -> {controller.hidden_size} -> {controller.output_size}")

    return best_genome, generation, model_type, is_seeded


def save_isolated_genome(genome, generation, source_session, model_type, is_seeded=False):
    """Save the genome as an isolated checkpoint."""
    output_dir = "best_genomes"
    os.makedirs(output_dir, exist_ok=True)

    # Create filename with model type, timestamp and generation
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seeded_tag = "_seeded" if is_seeded else ""
    filename = f"best_genome_{model_type}{seeded_tag}_gen{generation:05d}_{timestamp}.pkl"
    output_path = os.path.join(output_dir, filename)

    # Extract genome data
    controller = genome.controller

    # Convert weights to lists for serialization
    if hasattr(controller, '_use_torch') and controller._use_torch:
        w1 = controller.w1.cpu().tolist()
        b1 = controller.b1.cpu().tolist()
        w2 = controller.w2.cpu().tolist()
        b2 = controller.b2.cpu().tolist()
    else:
        w1 = controller.w1
        b1 = controller.b1
        w2 = controller.w2
        b2 = controller.b2

    # Build isolated genome data
    genome_data = {
        "extraction_info": {
            "timestamp": timestamp,
            "source_session": source_session,
            "source_generation": generation,
            "model_type": model_type,
            "is_seeded": is_seeded,
        },
        "genome": {
            "id": genome.id,
            "trust": genome.trust,
            "proteins": genome.proteins,
        },
        "controller": {
            "input_size": controller.input_size,
            "hidden_size": controller.hidden_size,
            "output_size": controller.output_size,
            "w1": w1,
            "b1": b1,
            "w2": w2,
            "b2": b2,
        },
        "visual_state": {
            "correct_predictions": getattr(genome, 'correct_predictions', 0),
            "total_predictions": getattr(genome, 'total_predictions', 0),
            "consecutive_correct": getattr(genome, 'consecutive_correct', 0),
        }
    }

    # For GRV models, include the vocabulary for inference
    if model_type == "grv-blankfill":
        try:
            from genreg_visual_env import get_vocabulary
            vocabulary = get_vocabulary()
            genome_data["vocabulary"] = vocabulary
            print(f"  Included vocabulary: {len(vocabulary)} words")
        except Exception as e:
            print(f"  Warning: Could not load vocabulary: {e}")

    # Save
    with open(output_path, 'wb') as f:
        pickle.dump(genome_data, f)

    # Get file size
    file_size_bytes = os.path.getsize(output_path)
    file_size_str = format_size(file_size_bytes)

    print(f"\nSaved isolated genome to:")
    print(f"  {output_path}")
    print(f"  Size: {file_size_str}")

    # Also save a summary text file
    summary_path = output_path.replace('.pkl', '_info.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 50 + "\n")
        f.write("BEST GENOME EXTRACTION\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Extracted: {timestamp}\n")
        f.write(f"Source: {source_session}\n")
        f.write(f"Generation: {generation}\n")
        f.write(f"Model Type: {model_type}\n")
        f.write(f"Seeded: {'Yes' if is_seeded else 'No'}\n\n")
        f.write(f"Genome ID: {genome.id}\n")
        f.write(f"Trust: {genome.trust:.2f}\n\n")
        f.write(f"Network Architecture:\n")
        f.write(f"  Input:  {controller.input_size}")
        if controller.input_size == 128:
            f.write(" (VAE latent)")
        elif controller.input_size == 10000:
            f.write(" (100x100 raw pixels)")
        elif controller.input_size == 784:
            f.write(" (28x28 MNIST)")
        elif controller.input_size == 16384:
            f.write(" (128x128 Caltech grayscale)")
        elif controller.input_size == 49152:
            f.write(" (128x128x3 Caltech RGB)")
        elif controller.input_size == 40000:
            f.write(" (400x100 GRV blank-fill)")
        f.write("\n")
        f.write(f"  Hidden: {controller.hidden_size}\n")
        f.write(f"  Output: {controller.output_size}")
        if controller.output_size == 26:
            f.write(" (a-z)")
        elif controller.output_size == 10:
            f.write(" (0-9)")
        elif controller.output_size == 102:
            f.write(" (Caltech-101 categories)")
        elif controller.output_size > 100 and controller.input_size == 40000:
            f.write(f" ({controller.output_size} vocabulary words)")
        f.write("\n\n")

        # Add vocabulary info for GRV models
        if model_type == "grv-blankfill" and "vocabulary" in genome_data:
            f.write(f"Vocabulary: {len(genome_data['vocabulary'])} words\n")
            f.write(f"  First 20: {genome_data['vocabulary'][:20]}\n\n")

        f.write(f"File Size: {file_size_str} ({file_size_bytes:,} bytes)\n")

    print(f"  {summary_path}")

    return output_path


# ================================================================
# WATCH MODE - Monitor for new checkpoints
# ================================================================
def get_all_checkpoint_files():
    """Get all checkpoint files with their metadata."""
    checkpoint_dirs = [
        ("checkpoints_alphabet", "alphabet"),
        ("checkpoints_mnist", "mnist"),
        ("checkpoints_caltech", "caltech"),
        ("checkpoints_visual", "grv"),
        ("checkpoints_visual_gpu", "grv-gpu"),
    ]

    all_checkpoints = {}  # path -> (mtime, size, session, cp_type, generation)

    for base_dir, cp_type in checkpoint_dirs:
        if not os.path.exists(base_dir):
            continue

        for session in os.listdir(base_dir):
            session_path = os.path.join(base_dir, session)
            if os.path.isdir(session_path):
                for f in os.listdir(session_path):
                    if f.startswith("checkpoint_gen_") and f.endswith(".pkl"):
                        cp_path = os.path.join(session_path, f)
                        try:
                            mtime = os.path.getmtime(cp_path)
                            size = os.path.getsize(cp_path)

                            # Extract generation from filename
                            gen_num = 0
                            if "gen_" in f:
                                try:
                                    gen_num = int(f.split("gen_")[1].split(".")[0])
                                except:
                                    pass

                            all_checkpoints[cp_path] = {
                                'mtime': mtime,
                                'size': size,
                                'session': session,
                                'type': cp_type,
                                'generation': gen_num,
                                'path': cp_path,
                            }
                        except:
                            pass

    return all_checkpoints


def get_extracted_generations():
    """Get set of already extracted (session, generation) pairs."""
    extracted = set()
    genome_dir = "best_genomes"

    if not os.path.exists(genome_dir):
        return extracted

    for f in os.listdir(genome_dir):
        if f.endswith('.pkl') and f.startswith('best_genome_'):
            # Parse filename: best_genome_{type}_gen{gen}_{timestamp}.pkl
            parts = f.replace('.pkl', '').split('_')
            for part in parts:
                if part.startswith('gen') and len(part) > 3:
                    try:
                        gen_num = int(part[3:])
                        # We track by generation number globally
                        extracted.add(gen_num)
                    except:
                        pass

    return extracted


def extract_and_save_silent(checkpoint_info):
    """Extract and save genome without user interaction."""
    try:
        # Try to load checkpoint
        cp_path = checkpoint_info['path']
        cp_size = checkpoint_info['size']

        if cp_size < 1000:
            print(f"  Skipping - file too small ({cp_size} bytes)")
            return None

        population, generation, _, _ = load_checkpoint(cp_path)
        print(f"  Loaded generation {generation} with {population.size} genomes")

        # Find best genome
        best_genome = max(population.genomes, key=lambda g: g.trust)

        # Get model type
        controller = best_genome.controller
        model_type = get_model_type(controller.input_size)

        # Check if seeded
        is_seeded = "_seeded" in checkpoint_info.get('session', '')

        print(f"  Best genome: ID={best_genome.id}, Trust={best_genome.trust:.2f}")

        # Save
        output_path = save_isolated_genome(
            best_genome,
            generation,
            checkpoint_info['session'],
            model_type,
            is_seeded
        )

        return output_path

    except Exception as e:
        print(f"  Failed to extract: {e}")
        return None


def watch_mode(poll_interval=60, target_type=None):
    """
    Watch for new checkpoints and auto-extract best genomes.

    Args:
        poll_interval: Seconds between checks
        target_type: Optional filter for checkpoint type (e.g., 'caltech')
    """
    print("\n" + "=" * 60)
    print("WATCH MODE - Auto-Extract Best Genomes")
    print("=" * 60)
    print(f"\nPolling interval: {poll_interval} seconds")
    if target_type:
        print(f"Filtering for: {target_type}")
    print("Press Ctrl+C to stop\n")
    print("-" * 60)

    # Track what we've already processed
    processed_checkpoints = set()  # (session, generation) pairs
    extracted_gens = get_extracted_generations()

    print(f"Already extracted generations: {sorted(extracted_gens) if extracted_gens else 'none'}")
    print("-" * 60 + "\n")

    iteration = 0
    try:
        while True:
            iteration += 1
            current_time = datetime.now().strftime("%H:%M:%S")

            # Get current checkpoints
            all_checkpoints = get_all_checkpoint_files()

            # Find new checkpoints to process
            new_checkpoints = []
            for cp_path, cp_info in all_checkpoints.items():
                session = cp_info['session']
                gen = cp_info['generation']
                cp_type = cp_info['type']

                # Filter by type if specified
                if target_type and target_type.lower() not in cp_type.lower():
                    continue

                # Skip if already processed this session
                key = (session, gen)
                if key in processed_checkpoints:
                    continue

                # Skip if we already have this generation extracted
                if gen in extracted_gens:
                    processed_checkpoints.add(key)
                    continue

                # Skip small/corrupt files
                if cp_info['size'] < 1000:
                    continue

                new_checkpoints.append(cp_info)

            if new_checkpoints:
                # Sort by generation (process in order)
                new_checkpoints.sort(key=lambda x: x['generation'])

                for cp_info in new_checkpoints:
                    session = cp_info['session']
                    gen = cp_info['generation']

                    print(f"[{current_time}] NEW CHECKPOINT DETECTED!")
                    print(f"  Session: {session}")
                    print(f"  Generation: {gen}")
                    print(f"  Type: {cp_info['type']}")
                    print(f"  Size: {format_size(cp_info['size'])}")

                    # Extract
                    output_path = extract_and_save_silent(cp_info)

                    if output_path:
                        print(f"  SUCCESS: Extracted to {output_path}\n")
                        extracted_gens.add(gen)
                    else:
                        print(f"  FAILED: Could not extract\n")

                    # Mark as processed either way
                    processed_checkpoints.add((session, gen))

            else:
                # No new checkpoints, show waiting message
                print(f"\r[{current_time}] Watching... (iteration {iteration}, {len(extracted_gens)} genomes extracted)", end="", flush=True)

            # Wait before next poll
            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print(f"\n\n" + "=" * 60)
        print("WATCH MODE STOPPED")
        print("=" * 60)
        print(f"Extracted {len(extracted_gens)} genomes total")
        print("=" * 60 + "\n")


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Extract best genome from checkpoint")
    parser.add_argument("--watch", action="store_true",
                        help="Watch mode: monitor for new checkpoints and auto-extract")
    parser.add_argument("--interval", type=int, default=300,
                        help="Poll interval in seconds for watch mode (default: 300)")
    parser.add_argument("--type", type=str, default=None,
                        help="Filter checkpoint type (e.g., 'caltech', 'mnist')")
    args = parser.parse_args()

    if args.watch:
        watch_mode(poll_interval=args.interval, target_type=args.type)
        return

    # Original interactive mode
    print("\n" + "=" * 60)
    print("EXTRACT BEST GENOME")
    print("=" * 60)
    print("Extract the best performing genome from a checkpoint")
    print("and save it as an isolated file.")
    print()
    print("Supports:")
    print("  - Alphabet models (10K pixels or 128-dim VAE)")
    print("  - MNIST models (784 pixels)")
    print("  - Caltech-101 models (16384 pixels)")
    print("  - GRV Blank-Fill models (40K pixels)")
    print()
    print("TIP: Use --watch to auto-extract new checkpoints as they're saved")

    # Select checkpoint
    checkpoint_info = select_checkpoint()

    # Extract best genome
    best_genome, generation, model_type, is_seeded = extract_best_genome(checkpoint_info)

    # Confirm
    print("\n" + "-" * 40)
    response = input("Save this genome? (Y/n): ").strip().lower()
    if response == 'n':
        print("Cancelled.")
        sys.exit(0)

    # Save
    output_path = save_isolated_genome(
        best_genome,
        generation,
        checkpoint_info['session'],
        model_type,
        is_seeded
    )

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)
    print(f"\nYou can load this genome with:")
    print(f"  with open('{output_path}', 'rb') as f:")
    print(f"      genome_data = pickle.load(f)")
    print()
    print("The genome_data dict contains:")
    print("  - extraction_info: timestamp, source, model_type")
    print("  - genome: id, trust, proteins")
    print("  - controller: input_size, hidden_size, output_size, weights")
    if model_type == "grv-blankfill":
        print("  - vocabulary: list of vocabulary words (for GRV inference)")
    print()


if __name__ == "__main__":
    main()
