"""
Generate frequency heatmap for a dataset
Called by Snakemake datasetheatmap rule
"""

import sys
sys.path.insert(0, "src/evaluation")

from plot_sequence_frequencies import plot_frequency_heatmap

# Generate heatmap for the dataset
plot_frequency_heatmap(
    snakemake.input.dataset,
    output_path=snakemake.output.heatmap,
    title="IReD Dataset - Sequence Frequencies"
)

print(f"Dataset heatmap saved to {snakemake.output.heatmap}")
