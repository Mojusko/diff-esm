"""
Plot amino acid frequency heatmaps from FASTA files
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from typing import List, Tuple
import gzip


def load_fasta(fasta_path: str) -> List[str]:
    """Load sequences from FASTA file (supports .gz)"""
    sequences = []
    is_gzipped = fasta_path.endswith('.gz')
    open_fn = gzip.open if is_gzipped else open
    mode = 'rt' if is_gzipped else 'r'
    
    with open_fn(fasta_path, mode) as f:
        seq = ''
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if seq:
                    sequences.append(seq)
                seq = ''
            else:
                seq += line
        if seq:
            sequences.append(seq)
    
    return sequences


def analyze_aa_frequencies(sequences: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Analyze amino acid frequencies at each position
    
    Args:
        sequences: List of protein sequences (can have different lengths)
    
    Returns:
        freq_matrix: (n_amino_acids, seq_length) frequency matrix
        amino_acids: List of amino acid characters (sorted)
    """
    if not sequences:
        raise ValueError("No sequences provided")
    
    # Find max length and pad sequences with gaps if needed
    seq_length = max(len(seq) for seq in sequences)
    
    # Pad sequences to max length with '-' (gap character)
    padded_sequences = [seq + '-' * (seq_length - len(seq)) for seq in sequences]
    
    # Count amino acids at each position
    position_counts = []
    for pos in range(seq_length):
        aa_at_pos = [seq[pos] for seq in padded_sequences]
        counts = Counter(aa_at_pos)
        position_counts.append(counts)
    
    # Get all unique amino acids (sorted)
    all_aa = set()
    for counts in position_counts:
        all_aa.update(counts.keys())
    amino_acids = sorted(list(all_aa))
    
    # Build frequency matrix
    freq_matrix = np.zeros((len(amino_acids), seq_length))
    
    for pos_idx, counts in enumerate(position_counts):
        total = sum(counts.values())
        for aa_idx, aa in enumerate(amino_acids):
            freq_matrix[aa_idx, pos_idx] = counts.get(aa, 0) / total
    
    return freq_matrix, amino_acids


def plot_frequency_heatmap(
    fasta_path: str,
    output_path: str = "frequency_heatmap.png",
    figsize: Tuple[int, int] = None,
    show_values: bool = False,
    cmap: str = "RdYlGn",
    title: str = None
):
    """
    Create amino acid frequency heatmap from FASTA file
    
    Args:
        fasta_path: Path to FASTA file
        output_path: Path to save plot
        figsize: Figure size (width, height). Auto-calculated if None
        show_values: Whether to show frequency values in cells
        cmap: Colormap name
        title: Plot title
    """
    # Load sequences
    print(f"Loading sequences from {fasta_path}...")
    sequences = load_fasta(fasta_path)
    print(f"Loaded {len(sequences)} sequences")
    
    if not sequences:
        raise ValueError("No sequences found in FASTA file")
    
    seq_length = len(sequences[0])
    print(f"Sequence length: {seq_length}")
    
    # Analyze frequencies
    print("Analyzing amino acid frequencies...")
    freq_matrix, amino_acids = analyze_aa_frequencies(sequences)
    
    # Auto-calculate figure size if not provided
    if figsize is None:
        width = max(20, seq_length * 0.3)
        height = max(10, len(amino_acids) * 0.5)
        figsize = (width, height)
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    im = ax.imshow(freq_matrix, cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=1)
    
    # Add values in cells if requested
    if show_values:
        for i in range(len(amino_acids)):
            for j in range(seq_length):
                value = freq_matrix[i, j]
                if value > 0.01:  # Only show non-zero values
                    text_color = 'white' if value > 0.5 else 'black'
                    ax.text(j, i, f'{value:.2f}',
                           ha="center", va="center", color=text_color, fontsize=8)
    
    # Set labels
    ax.set_yticks(np.arange(len(amino_acids)))
    ax.set_yticklabels(amino_acids, fontsize=12)
    ax.set_xticks(np.arange(0, seq_length, max(1, seq_length // 50)))
    ax.set_xticklabels(np.arange(0, seq_length, max(1, seq_length // 50)), fontsize=10)
    
    ax.set_xlabel('Position', fontsize=14)
    ax.set_ylabel('Amino Acid', fontsize=14)
    
    if title:
        ax.set_title(title, fontsize=16)
    else:
        ax.set_title(f'Amino Acid Frequencies (n={len(sequences)})', fontsize=16)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, aspect=40)
    cbar.set_label('Frequency', fontsize=12)
    
    # Tight layout
    plt.tight_layout()
    
    # Save
    print(f"Saving plot to {output_path}...")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print("Done!")
    
    return fig, ax


def calculate_entropy(sequences: List[str]) -> np.ndarray:
    """
    Calculate Shannon entropy at each position
    
    Args:
        sequences: List of protein sequences
    
    Returns:
        entropy: Array of entropy values for each position
    """
    freq_matrix, _ = analyze_aa_frequencies(sequences)
    
    # Calculate Shannon entropy at each position
    entropy = np.zeros(freq_matrix.shape[1])
    for pos in range(freq_matrix.shape[1]):
        freqs = freq_matrix[:, pos]
        # Shannon entropy: -sum(p * log2(p))
        freqs = freqs[freqs > 0]  # Remove zeros
        entropy[pos] = -np.sum(freqs * np.log2(freqs))
    
    return entropy


def plot_position_entropy(
    fasta_path: str,
    output_path: str = "position_entropy.png",
    figsize: Tuple[int, int] = (16, 6)
):
    """
    Plot Shannon entropy at each position (measures diversity)
    
    Args:
        fasta_path: Path to FASTA file
        output_path: Path to save plot
        figsize: Figure size
    """
    # Load and analyze
    sequences = load_fasta(fasta_path)
    entropy = calculate_entropy(sequences)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(entropy, linewidth=2)
    ax.set_xlabel('Position', fontsize=12)
    ax.set_ylabel('Shannon Entropy', fontsize=12)
    ax.set_title(f'Position-wise Diversity (n={len(sequences)})', fontsize=14)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Entropy plot saved to {output_path}")
    
    return fig, ax


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Plot amino acid frequency heatmaps from FASTA')
    parser.add_argument('fasta', type=str, help='Path to FASTA file')
    parser.add_argument('--output', type=str, default='frequency_heatmap.png', help='Output path')
    parser.add_argument('--show-values', action='store_true', help='Show frequency values in cells')
    parser.add_argument('--cmap', type=str, default='RdYlGn', help='Colormap (e.g., RdYlGn, viridis)')
    parser.add_argument('--title', type=str, default=None, help='Plot title')
    parser.add_argument('--entropy', action='store_true', help='Also plot position entropy')
    
    args = parser.parse_args()
    
    # Plot heatmap
    plot_frequency_heatmap(
        args.fasta,
        output_path=args.output,
        show_values=args.show_values,
        cmap=args.cmap,
        title=args.title
    )
    
    # Plot entropy if requested
    if args.entropy:
        entropy_path = args.output.replace('.png', '_entropy.png')
        plot_position_entropy(args.fasta, output_path=entropy_path)
