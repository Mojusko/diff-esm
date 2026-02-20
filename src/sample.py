"""
Sample protein sequences from trained ESM2 diffusion model
Supports three sampling methods:
- diffusion: Iterative denoising from random noise
- gibbs: Gibbs sampling with iterative masking
- pseudolikelihood: Pseudolikelihood-based sampling
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM
import argparse
import numpy as np
from tqdm import tqdm
import os

# Import the model class from train.py
import sys
sys.path.append(os.path.dirname(__file__))
from train import DiscreteDiffusionESM2


def load_model_and_tokenizer(checkpoint_path, model_name, num_timesteps, device, 
                             use_pretrained=False, use_lora=False, lora_rank=8, 
                             freeze_encoder=False, lambda_weights='uniform'):
    """Load model and tokenizer from checkpoint or fresh pretrained model"""
    
    # Load tokenizer
    if not use_pretrained and checkpoint_path:
        # Try to load tokenizer from checkpoint directory first
        checkpoint_dir = os.path.dirname(checkpoint_path)
        tokenizer_path = os.path.join(checkpoint_dir, "tokenizer")
        
        if os.path.exists(tokenizer_path):
            print(f"Loading tokenizer from {tokenizer_path}")
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            print(f"Tokenizer not found locally, downloading from {model_name}")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
    else:
        print(f"Loading tokenizer from {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    vocab_size = tokenizer.vocab_size
    
    # Create model with matching architecture
    print(f"Creating model: use_lora={use_lora}, lora_rank={lora_rank}, freeze_encoder={freeze_encoder}")
    model = DiscreteDiffusionESM2(
        model_name=model_name,
        vocab_size=vocab_size,
        num_timesteps=num_timesteps,
        freeze_encoder=freeze_encoder,
        lambda_weights=lambda_weights,
        use_lora=use_lora,
        lora_rank=lora_rank
    ).to(device)
    
    if use_pretrained:
        # Use fresh pretrained ESM2 model (no fine-tuning)
        print(f"Using fresh pretrained ESM2 model: {model_name}")
        print("(Skipping checkpoint loading - using original weights)")
    else:
        # Load fine-tuned checkpoint
        print(f"Loading fine-tuned model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Load with non-strict to handle missing position embeddings
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Warning: Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys}")
    
    model.eval()
    print("Model loaded successfully!")
    
    return model, tokenizer


def get_valid_token_ids(tokenizer):
    """Get valid amino acid token IDs (exclude special tokens)"""
    # ESM2 amino acids: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y, X
    amino_acids = 'ACDEFGHIKLMNPQRSTVWYX'
    valid_ids = []
    for aa in amino_acids:
        token_id = tokenizer.convert_tokens_to_ids(aa)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            valid_ids.append(token_id)
    return torch.tensor(valid_ids, dtype=torch.long)


def sample_diffusion(model, tokenizer, num_samples, seq_length, num_timesteps, device, temperature=1.0, debug=False):
    """
    Sample using diffusion reverse process (CFP-GEN style)
    Start from random amino acids and iteratively denoise
    Properly handles CLS/EOS tokens for ESM2
    """
    print(f"Sampling {num_samples} sequences using diffusion (T={num_timesteps} steps)...")
    
    # Get valid amino acid token IDs
    valid_ids = get_valid_token_ids(tokenizer).to(device)
    num_valid = len(valid_ids)
    
    # Special token IDs
    cls_id = tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id
    mask_token_id = tokenizer.mask_token_id
    
    if debug:
        print(f"\nSpecial tokens: CLS={cls_id}, EOS={eos_id}, MASK={mask_token_id}")
        print(f"Valid amino acid tokens: {num_valid}")
        print(f"Valid token IDs: {valid_ids[:10].tolist()}...")
    
    # Start from random amino acid sequence (only for the actual sequence, not CLS/EOS)
    x_t_aa = valid_ids[torch.randint(0, num_valid, (num_samples, seq_length), device=device)]
    
    # Add CLS and EOS tokens
    actual_seq_len = seq_length + 2
    x_t = torch.full((num_samples, actual_seq_len), cls_id, device=device, dtype=torch.long)
    x_t[:, 0] = cls_id
    x_t[:, 1:-1] = x_t_aa
    x_t[:, -1] = eos_id
    
    if debug:
        print(f"\nInitialized x_t with shape: {x_t.shape}")
        print(f"Initial sequences (with CLS/EOS):")
        for i in range(min(num_samples, 3)):
            tokens = [tokenizer.decode([id]) for id in x_t[i].cpu().tolist()]
            print(f"  Sample {i+1}: {''.join(tokens)}")
    
    # Reverse diffusion process
    with torch.no_grad():
        for t in tqdm(reversed(range(num_timesteps)), total=num_timesteps, desc="Denoising"):
            if debug and (t % 20 == 0 or t == 0):
                print(f"\n{'='*60}")
                print(f"Timestep {t}/{num_timesteps}")
                print(f"{'='*60}")
            
            # Get model prediction for x_0
            logits = model(x_t)  # [batch_size, seq_len, vocab_size]
            
            if debug and (t % 20 == 0 or t == 0):
                print(f"Logits shape: {logits.shape}")
                print(f"Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
            
            # DEBUG: Check for NaN/Inf in logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"\n❌ ERROR: NaN/Inf detected in logits at timestep {t}")
                print(f"   NaN count: {torch.isnan(logits).sum().item()}")
                print(f"   Inf count: {torch.isinf(logits).sum().item()}")
                print(f"   Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
                raise ValueError("Model produced NaN/Inf logits - checkpoint may be corrupted")
            
            # Apply temperature
            logits = logits / temperature
            
            # Extract only valid amino acid logits for numerical stability
            # Shape: [batch_size, seq_len, num_valid_amino_acids]
            valid_logits = logits[:, :, valid_ids]
            
            if debug and (t % 20 == 0 or t == 0):
                print(f"Valid logits shape: {valid_logits.shape}")
                print(f"Valid logits range: [{valid_logits.min().item():.4f}, {valid_logits.max().item():.4f}]")
            
            # Apply softmax only on valid tokens
            valid_probs = F.softmax(valid_logits, dim=-1)
            
            # DEBUG: Check for NaN/Inf in probabilities
            if torch.isnan(valid_probs).any() or torch.isinf(valid_probs).any():
                print(f"\n❌ ERROR: NaN/Inf detected in probabilities at timestep {t}")
                print(f"   NaN count: {torch.isnan(valid_probs).sum().item()}")
                print(f"   Inf count: {torch.isinf(valid_probs).sum().item()}")
                print(f"   Valid logits range: [{valid_logits.min().item():.4f}, {valid_logits.max().item():.4f}]")
                raise ValueError("Softmax produced NaN/Inf probabilities")
            
            # Sample only amino acid positions (exclude CLS at 0 and EOS at -1)
            aa_probs = valid_probs[:, 1:-1, :]  # Shape: [batch, seq_length, num_valid]
            sampled_indices = torch.multinomial(aa_probs.reshape(-1, num_valid), 1).squeeze(-1)
            x_0_pred_aa = valid_ids[sampled_indices].view(num_samples, seq_length)
            
            if debug and (t % 20 == 0 or t == 0):
                print(f"Sampled indices shape: {sampled_indices.shape}")
                print(f"x_0_pred_aa shape: {x_0_pred_aa.shape}")
            
            if t > 0:
                # Add noise for next step: remask based on alpha schedule (only amino acids)
                alpha_t = model.alphas[t].item()
                keep_mask_aa = torch.rand(num_samples, seq_length, device=device) < alpha_t
                mask_tokens_aa = torch.full((num_samples, seq_length), mask_token_id, device=device)
                x_t_aa = torch.where(keep_mask_aa, x_0_pred_aa, mask_tokens_aa)
                
                # Reconstruct full sequence with CLS/EOS
                x_t[:, 0] = cls_id
                x_t[:, 1:-1] = x_t_aa
                x_t[:, -1] = eos_id
                
                if debug and (t % 20 == 0 or t == 0):
                    print(f"alpha_t = {alpha_t:.6f}")
                    print(f"Fraction kept: {keep_mask_aa.float().mean().item():.4f}")
            else:
                # Final step - use prediction directly with CLS/EOS
                x_t[:, 0] = cls_id
                x_t[:, 1:-1] = x_0_pred_aa
                x_t[:, -1] = eos_id
            
            if debug and (t % 20 == 0 or t == 0):
                print(f"Current sequences:")
                for i in range(min(num_samples, 3)):
                    tokens = [tokenizer.decode([id]) for id in x_t[i].cpu().tolist()]
                    print(f"  Sample {i+1}: {''.join(tokens)}")
    
    return x_t


def sample_gibbs(model, tokenizer, num_samples, seq_length, num_iterations, device, temperature=1.0):
    """
    Sample using Gibbs sampling
    Start from masks and iteratively resample positions
    """
    print(f"Sampling {num_samples} sequences using Gibbs sampling ({num_iterations} iterations)...")
    
    # Start from all mask tokens
    mask_token_id = tokenizer.mask_token_id
    x = torch.full((num_samples, seq_length), mask_token_id, dtype=torch.long, device=device)
    
    with torch.no_grad():
        for iteration in tqdm(range(num_iterations), desc="Gibbs iterations"):
            # Get model prediction
            logits = model(x)  # [batch_size, seq_len, vocab_size]
            
            # DEBUG: Check for NaN/Inf in logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"\n⚠️  WARNING: NaN/Inf detected in logits at iteration {iteration}")
                print(f"   NaN count: {torch.isnan(logits).sum().item()}")
                print(f"   Inf count: {torch.isinf(logits).sum().item()}")
                print(f"   Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
                raise ValueError("Model produced NaN/Inf logits - checkpoint may be corrupted")
            
            # Apply temperature
            logits = logits / temperature
            
            # Sample all positions
            probs = F.softmax(logits, dim=-1)
            
            # DEBUG: Check for NaN/Inf in probabilities
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                print(f"\n⚠️  WARNING: NaN/Inf detected in probabilities at iteration {iteration}")
                print(f"   NaN count: {torch.isnan(probs).sum().item()}")
                print(f"   Inf count: {torch.isinf(probs).sum().item()}")
                raise ValueError("Softmax produced NaN/Inf probabilities")
            
            x_new = torch.multinomial(probs.view(-1, model.vocab_size), 1).view(num_samples, seq_length)
            
            # Randomly decide which positions to update (Gibbs step)
            # Update fraction decreases over iterations
            update_prob = max(0.1, 1.0 - iteration / num_iterations)
            update_mask = torch.rand(num_samples, seq_length, device=device) < update_prob
            x = torch.where(update_mask, x_new, x)
    
    return x


def sample_pseudolikelihood(model, tokenizer, num_samples, seq_length, device, temperature=1.0):
    """
    Sample using pseudolikelihood
    Start from masks and fill in position by position
    """
    print(f"Sampling {num_samples} sequences using pseudolikelihood...")
    
    # Start with all mask tokens
    mask_token_id = tokenizer.mask_token_id
    x = torch.full((num_samples, seq_length), mask_token_id, dtype=torch.long, device=device)
    
    with torch.no_grad():
        # Generate each position sequentially
        for pos in tqdm(range(seq_length), desc="Generating positions"):
            # Get model prediction for current state
            logits = model(x)[:, pos, :]  # [batch_size, vocab_size]
            
            # DEBUG: Check for NaN/Inf in logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"\n⚠️  WARNING: NaN/Inf detected in logits at position {pos}")
                print(f"   NaN count: {torch.isnan(logits).sum().item()}")
                print(f"   Inf count: {torch.isinf(logits).sum().item()}")
                print(f"   Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
                print(f"   Input tokens at pos {pos}: {x[:5, max(0, pos-5):pos+5]}")
                raise ValueError("Model produced NaN/Inf logits - checkpoint may be corrupted")
            
            # Apply temperature
            logits = logits / temperature
            
            # Sample this position
            probs = F.softmax(logits, dim=-1)
            
            # DEBUG: Check for NaN/Inf in probabilities
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                print(f"\n⚠️  WARNING: NaN/Inf detected in probabilities at position {pos}")
                print(f"   NaN count: {torch.isnan(probs).sum().item()}")
                print(f"   Inf count: {torch.isinf(probs).sum().item()}")
                print(f"   Min prob: {probs.min().item():.10f}")
                print(f"   Max prob: {probs.max().item():.10f}")
                raise ValueError("Softmax produced NaN/Inf probabilities")
            
            # Clamp probabilities to avoid numerical issues
            probs = torch.clamp(probs, min=1e-8)
            probs = probs / probs.sum(dim=-1, keepdim=True)  # Renormalize
            
            sampled_token = torch.multinomial(probs, 1).squeeze(-1)
            
            # Update this position
            x[:, pos] = sampled_token
    
    return x


def sequences_to_strings(sequences, tokenizer):
    """Convert token sequences to amino acid strings"""
    sequences_str = []
    for seq in sequences:
        # Decode tokens to string
        tokens = seq.cpu().tolist()
        # Filter out special tokens
        amino_acids = []
        for token_id in tokens:
            token = tokenizer.decode([token_id])
            # Only keep single amino acid characters
            if len(token) == 1 and token.isalpha() and token.isupper():
                amino_acids.append(token)
        sequences_str.append(''.join(amino_acids))
    return sequences_str


def save_sequences(sequences, output_path):
    """Save sequences to FASTA format"""
    with open(output_path, 'w') as f:
        for i, seq in enumerate(sequences):
            f.write(f">generated_sequence_{i+1}\n")
            # Write in lines of 60 characters
            for j in range(0, len(seq), 60):
                f.write(seq[j:j+60] + '\n')
    print(f"Saved {len(sequences)} sequences to {output_path}")


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set random seed for reproducibility
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        print(f"Random seed set to {args.seed}")
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(
        args.checkpoint,
        args.model_name,
        args.num_timesteps,
        device,
        use_pretrained=args.use_pretrained,
        use_lora=getattr(args, 'use_lora', False),
        lora_rank=getattr(args, 'lora_rank', 8),
        freeze_encoder=getattr(args, 'freeze_encoder', False),
        lambda_weights=getattr(args, 'lambda_weights', 'uniform')
    )
    
    # Sample sequences based on method
    if args.method == 'diffusion':
        sequences = sample_diffusion(
            model, tokenizer, 
            args.num_samples, 
            args.seq_length,
            args.num_timesteps,
            device,
            args.temperature,
            debug=args.debug
        )
    elif args.method == 'gibbs':
        num_iterations = args.num_iterations if args.num_iterations else args.num_timesteps
        sequences = sample_gibbs(
            model, tokenizer,
            args.num_samples,
            args.seq_length,
            num_iterations,
            device,
            args.temperature
        )
    elif args.method == 'pseudolikelihood':
        sequences = sample_pseudolikelihood(
            model, tokenizer,
            args.num_samples,
            args.seq_length,
            device,
            args.temperature
        )
    else:
        raise ValueError(f"Unknown sampling method: {args.method}")
    
    # Convert to strings
    sequences_str = sequences_to_strings(sequences, tokenizer)
    
    # Print samples
    print("\n" + "="*80)
    print(f"Generated {len(sequences_str)} sequences:")
    print("="*80)
    for i, seq in enumerate(sequences_str[:args.print_samples]):
        print(f"\nSequence {i+1} (length={len(seq)}):")
        print(seq)
    if len(sequences_str) > args.print_samples:
        print(f"\n... and {len(sequences_str) - args.print_samples} more sequences")
    
    # Save to file
    if hasattr(args, 'output_file') and args.output_file:
        # Use specific output file path (from Snakemake or --output_file arg)
        output_path = args.output_file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    else:
        # Use output_dir + method name (standalone mode)
        os.makedirs(args.output_dir, exist_ok=True)
        output_path = os.path.join(args.output_dir, f'{args.method}_samples.fasta')
    
    save_sequences(sequences_str, output_path)
    
    print("\n" + "="*80)
    print("Sampling complete!")


if __name__ == '__main__':
    # Check if running from Snakemake
    try:
        snakemake
        running_from_snakemake = True
    except NameError:
        running_from_snakemake = False
    
    if running_from_snakemake:
        # Extract parameters from Snakemake
        print("Running from Snakemake")
        
        # Create args namespace
        args = argparse.Namespace()
        
        # Get model config and sampling config
        model_cfg = snakemake.params.model_config
        sampling_cfg = snakemake.params.sampling_config
        
        # Model parameters
        args.checkpoint = snakemake.input.checkpoint
        args.use_lora = model_cfg.get('use_lora', False)
        args.lora_rank = model_cfg.get('lora_rank', 8)
        args.freeze_encoder = model_cfg.get('freeze_encoder', False)
        args.lambda_weights = model_cfg.get('lambda_weights', 'uniform')
        args.use_pretrained = sampling_cfg.get('use_pretrained', False)
        args.model_name = model_cfg['name']
        args.num_timesteps = model_cfg['num_timesteps']
        
        # Sampling parameters
        args.method = snakemake.params.get('method', 'diffusion')
        args.num_samples = sampling_cfg.get('num_samples', 1)
        args.seq_length = sampling_cfg.get('seq_length', 100)
        args.num_iterations = sampling_cfg.get('num_iterations', None)
        args.temperature = sampling_cfg.get('temperature', 1.0)
        args.seed = sampling_cfg.get('seed', None)
        
        # Output parameters
        args.output_dir = snakemake.params.get('output_dir', 'samples')
        args.print_samples = sampling_cfg.get('print_samples', 5)
        args.debug = snakemake.params.get('debug_mode', False)
        
        # Override output path to use Snakemake's output
        output_file = snakemake.output[0]
        args.output_file = output_file
        
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Method: {args.method}")
        print(f"Output: {output_file}")
        
        main(args)
        
    else:
        # Running standalone - use argparse
        parser = argparse.ArgumentParser(description='Sample sequences from trained diffusion model')
        
        # Model args
        parser.add_argument('--checkpoint', type=str, default=None,
                           help='Path to model checkpoint (optional if --use-pretrained)')
        parser.add_argument('--use-pretrained', action='store_true',
                           help='Use fresh pretrained ESM2 model instead of fine-tuned checkpoint')
        parser.add_argument('--model_name', type=str, default='facebook/esm2_t6_8M_UR50D',
                           help='ESM2 model name (must match training)')
        parser.add_argument('--num_timesteps', type=int, default=1000,
                           help='Number of diffusion timesteps (must match training)')
        parser.add_argument('--use_lora', action='store_true',
                           help='Model was trained with LoRA')
        parser.add_argument('--lora_rank', type=int, default=8,
                           help='LoRA rank used during training')
        parser.add_argument('--freeze_encoder', action='store_true',
                           help='Model was trained with frozen encoder')
        parser.add_argument('--lambda_weights', type=str, default='uniform',
                           help='Lambda weighting type used during training')
        
        # Sampling args
        parser.add_argument('--method', type=str, default='diffusion',
                           choices=['diffusion', 'gibbs', 'pseudolikelihood'],
                           help='Sampling method')
        parser.add_argument('--num_samples', type=int, default=10,
                           help='Number of sequences to generate')
        parser.add_argument('--seq_length', type=int, default=100,
                           help='Length of generated sequences')
        parser.add_argument('--num_iterations', type=int, default=None,
                           help='Number of iterations for Gibbs sampling (default: num_timesteps)')
        parser.add_argument('--temperature', type=float, default=1.0,
                           help='Sampling temperature (higher = more random)')
        parser.add_argument('--seed', type=int, default=None,
                           help='Random seed for reproducibility')
        
        # Output args
        parser.add_argument('--output_dir', type=str, default='./samples',
                           help='Output directory for generated sequences')
        parser.add_argument('--output_file', type=str, default=None,
                           help='Specific output file path (overrides output_dir + method)')
        parser.add_argument('--print_samples', type=int, default=5,
                           help='Number of samples to print to console')
        parser.add_argument('--debug', action='store_true',
                           help='Enable debug output during sampling')
        
        args = parser.parse_args()
        main(args)
