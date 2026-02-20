"""
Generate frequency heatmaps for sampled sequences
Called by Snakemake heatmaps rule
"""

import sys
sys.path.insert(0, "src/evaluation")

import matplotlib.pyplot as plt
from plot_sequence_frequencies import plot_frequency_heatmap, load_fasta, calculate_entropy

# Generate separate heatmaps for each sampling method
# Check which methods are available
methods = []

if hasattr(snakemake.input, 'diffusion') and hasattr(snakemake.output, 'diffusion_heatmap'):
    plot_frequency_heatmap(
        snakemake.input.diffusion,
        output_path=snakemake.output.diffusion_heatmap,
        title="Diffusion Sampling"
    )
    methods.append(('diffusion', snakemake.input.diffusion, '#2E86AB'))

if hasattr(snakemake.input, 'gibbs') and hasattr(snakemake.output, 'gibbs_heatmap'):
    plot_frequency_heatmap(
        snakemake.input.gibbs,
        output_path=snakemake.output.gibbs_heatmap,
        title="Gibbs Sampling"
    )
    methods.append(('gibbs', snakemake.input.gibbs, '#A23B72'))

if hasattr(snakemake.input, 'pseudolikelihood') and hasattr(snakemake.output, 'pseudolikelihood_heatmap'):
    plot_frequency_heatmap(
        snakemake.input.pseudolikelihood,
        output_path=snakemake.output.pseudolikelihood_heatmap,
        title="Pseudolikelihood Sampling"
    )
    methods.append(('pseudolikelihood', snakemake.input.pseudolikelihood, '#F18F01'))

# Generate combined entropy plot if we have multiple methods
if len(methods) > 0 and hasattr(snakemake.output, 'entropy_comparison'):
    print("Generating combined entropy plot...")
    
    # Load sequences and calculate entropy for each method
    entropies = []
    for name, fasta_path, color in methods:
        seqs = load_fasta(fasta_path)
        entropy = calculate_entropy(seqs)
        entropies.append((name, entropy, color))
    
    # Create combined plot
    fig, ax = plt.subplots(figsize=(16, 6))
    
    for name, entropy, color in entropies:
        ax.plot(entropy, linewidth=2, label=name.capitalize(), color=color)
    
    ax.set_xlabel('Position', fontsize=12)
    ax.set_ylabel('Shannon Entropy', fontsize=12)
    ax.set_title('Position-wise Diversity Comparison', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(snakemake.output.entropy_comparison, dpi=300, bbox_inches='tight')
    print(f"Combined entropy plot saved to {snakemake.output.entropy_comparison}")

