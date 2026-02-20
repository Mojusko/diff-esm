"""
Discrete Diffusion Training for ESM2
Based on DPLM (Diffusion Protein Language Models)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from transformers import EsmModel, AutoTokenizer
import argparse
from tqdm import tqdm
import os
import gzip
import wandb
from datetime import datetime
try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("Warning: peft library not available. LoRA will be disabled.")

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    print("Warning: pynvml library not available. GPU utilization monitoring will be disabled.")


class ProteinDataset(Dataset):
    """Dataset for protein sequences"""
    def __init__(self, sequences, tokenizer, max_length=512):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        # Tokenize
        tokens = self.tokenizer(seq, 
                               max_length=self.max_length,
                               padding='max_length',
                               truncation=True,
                               return_tensors='pt')
        return {
            'input_ids': tokens['input_ids'].squeeze(0),
            'attention_mask': tokens['attention_mask'].squeeze(0)
        }


class DiscreteDiffusionESM2(nn.Module):
    """ESM2 model with discrete diffusion objective"""

    def __init__(self, 
                model_name: str,
                vocab_size: int,
                num_timesteps: int = 100, 
                freeze_encoder: bool = False, 
                lambda_weights: str = 'uniform',
                use_lora: bool = False,
                lora_rank: int = 8):
        super().__init__()

        # Use standard EsmModel from transformers
        self.esm = EsmModel.from_pretrained(model_name)
        self.vocab_size = vocab_size
        self.num_timesteps = num_timesteps
        self.use_lora = use_lora
        
        # Apply LoRA if requested
        if use_lora:
            if not PEFT_AVAILABLE:
                raise ImportError("peft library required for LoRA. Install with: pip install peft")
            print(f"Applying LoRA with rank={lora_rank}")
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_rank * 2,  # Common practice: alpha = 2*r
                target_modules=["query", "value"],  # Apply to attention Q,V matrices
                lora_dropout=0.1,
                bias="none",
                task_type=None  # Not a standard task
            )
            self.esm = get_peft_model(self.esm, lora_config)
            self.esm.print_trainable_parameters()
        # Freeze ESM2 encoder if requested (after LoRA to freeze non-LoRA params)
        elif freeze_encoder:
            for param in self.esm.parameters():
                param.requires_grad = False
            print("ESM2 encoder frozen - only training LM head")

        else:
            print("ESM2 encoder unfrozen - training all parameters")

        self.lm_head = nn.Linear(self.esm.config.hidden_size, vocab_size)

        # Initialize with small weights to avoid NaN
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.lm_head.bias)
        
        # Initialize alpha schedule (geometric)
        self.register_buffer('alphas', self._get_alpha_schedule(num_timesteps))
        self.register_buffer('lambda_weights', self._get_lambda_weights(num_timesteps, weight_type=lambda_weights))

    def _get_lambda_weights(self, num_timesteps, weight_type='uniform'):
        """Get weighting schedule lambda^(t) for loss"""
        if weight_type == 'uniform':
            return torch.ones(num_timesteps)
        elif weight_type == 'snr':
            # Signal-to-noise ratio weighting (lower t gets higher weight)
            return torch.linspace(num_timesteps, 1, num_timesteps)
        else:
            return torch.ones(num_timesteps)


    def _get_alpha_schedule(self, num_timesteps, alpha_start=0.999, alpha_end=0.001):
        """Geometric alpha schedule: alpha_t decreases from alpha_start to alpha_end"""
        alphas = np.geomspace(alpha_start, alpha_end, num_timesteps)
        return torch.tensor(alphas, dtype=torch.float32)  # Keep in float32 for numerical stability with AMP
    
    def add_noise(self, x_0, t, mask_token_id):
        """
        Apply forward diffusion: q(x^t | x^0)
        Use amino acid noise instead of mask tokens for stability
        x^t ~ alpha_t * x_0 + (1 - alpha_t) * amino_acid_noise
        
        Args:
            x_0: Original sequence tokens
            t: Timestep indices  
            mask_token_id: The mask token ID (not used, kept for API compatibility)
        """
        batch_size, seq_len = x_0.shape
        
        # Get alpha_t for each sample (probability of keeping original token)
        alpha_t = self.alphas[t].view(-1, 1)  # [batch_size, 1]
        
        # Use random amino acid tokens as noise (more stable than masks)
        valid_ids = torch.tensor([*range(4, 25), 32], device=x_0.device)  # ESM2 amino acids (A-Y) + ID 32
        noise_tokens = valid_ids[torch.randint(0, len(valid_ids), (batch_size, seq_len), device=x_0.device)]
        
        # Bernoulli sampling: keep x_0 with prob alpha_t, replace with noise otherwise
        keep_mask = torch.bernoulli(alpha_t.expand_as(x_0)).bool()
        x_t = torch.where(keep_mask, x_0, noise_tokens)
        
        special_token_mask = (x_0 < 4) | (x_0 >= 32)  # tokens < 4 are special, 32 is <mask>
        x_t = torch.where(special_token_mask, x_0, x_t)

        return x_t
    
    def forward(self, input_ids, attention_mask=None):
        """Forward pass through ESM2 and prediction head"""
        outputs = self.esm(input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)
        return logits



def diffusion_loss(model, batch, mask_token_id, device, tokenizer):
    """Single training step with mask-based diffusion"""
    x_0 = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    batch_size = x_0.shape[0]
    
    # Force timestep to 0 (no noise - easiest denoising task for debugging)
    t = torch.zeros(batch_size, dtype=torch.long, device=device)
    
    # Add noise (mask tokens) to get x_t
    x_t = model.add_noise(x_0, t, mask_token_id)
    
    # for i in range(min(2, batch_size)):  # Print first 2 sequences
    #     print(f"\n=== Sample {i+1} (t={t[i].item()}) ===")
    #     print(f"Original: {tokenizer.decode(x_0[i], skip_special_tokens=False)}")
    #     print(f"Noised:   {tokenizer.decode(x_t[i], skip_special_tokens=False)}")

    # Predict x_0 from x_t
    logits = model(x_t, attention_mask=attention_mask)
    
    # Compute loss: -log p_θ(x^0 | x^t)
    # Use label smoothing to prevent overconfident predictions
    loss = F.cross_entropy(
        logits.view(-1, model.vocab_size),
        x_0.view(-1),
        reduction='none',
        ignore_index=0,  # ignore padding
        label_smoothing=0.1  # Add label smoothing for stability
    ).view(batch_size, -1)
    
    # Apply attention mask and lambda weighting
    loss = loss * attention_mask
    loss = loss.sum(dim=1)  # sum over sequence length
    
    # Weight by lambda^(t)
    lambda_t = model.lambda_weights[t]
    weighted_loss = (lambda_t * loss).mean()
    
    return weighted_loss


def load_protein_sequences(data_path):
    """Load protein sequences from file (supports .fasta, .fasta.gz, .gz)"""
    sequences = []
    
    # Determine if file is gzipped
    is_gzipped = data_path.endswith('.gz')
    is_fasta = '.fasta' in data_path or data_path.endswith('.fa')
    
    # Open file with appropriate method
    open_fn = gzip.open if is_gzipped else open
    mode = 'rt' if is_gzipped else 'r'
    
    if is_fasta:
        with open_fn(data_path, mode) as f:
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
    else:
        # Assume text file with one sequence per line
        with open_fn(data_path, mode) as f:
            sequences = [line.strip() for line in f if line.strip()]
    
    return sequences


def save_checkpoint(model, tokenizer, optimizer, epoch, loss, output_dir, filename="checkpoint.pt"):
    """Save model checkpoint with tokenizer"""
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, filename)
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, checkpoint_path)
    
    # Save tokenizer separately
    tokenizer_path = os.path.join(output_dir, "tokenizer")
    tokenizer.save_pretrained(tokenizer_path)
    
    print(f"Checkpoint saved to {checkpoint_path}")
    print(f"Tokenizer saved to {tokenizer_path}")


def load_checkpoint(checkpoint_path, model, optimizer=None, device='cuda'):
    """Load model checkpoint and optionally optimizer state"""
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}, starting from scratch")
        return 0, None
    
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load model state dict with strict=False to handle architecture mismatches
    missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    
    if missing_keys:
        print(f"Warning: Missing keys in checkpoint: {missing_keys[:5]}...")  # Print first 5
    if unexpected_keys:
        print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys[:5]}...")  # Print first 5
    
    # Only load optimizer state if requested and architectures match
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("Optimizer state loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load optimizer state: {e}")
            print("Continuing with fresh optimizer state")
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', None)
    
    print(f"Checkpoint loaded: epoch {epoch}, loss {loss}")
    return epoch, loss


def main(args):
    # Print all parameters
    print("=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"\n--- Model Configuration ---")
    print(f"Model: {args.model_name}")
    print(f"Num timesteps: {args.num_timesteps}")
    print(f"Max length: {args.max_length}")
    print(f"Lambda weights: {args.lambda_weights}")
    print(f"Freeze encoder: {args.freeze_encoder}")
    print(f"Use LoRA: {args.use_lora}")
    if args.use_lora:
        print(f"LoRA rank: {args.lora_rank}")
    print(f"\n--- Training Configuration ---")
    print(f"Batch size: {args.batch_size}")
    print(f"Num epochs: {args.num_epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Grad clip: {args.grad_clip}")
    print(f"Mixed precision (AMP): {getattr(args, 'use_amp', False)}")
    print(f"Log interval: {args.log_interval}")
    print(f"Save interval: {args.save_interval}")
    print(f"\n--- Data Configuration ---")
    print(f"Data path: {args.data_path}")
    print(f"Max sequences: {args.max_sequences if args.max_sequences else 'All'}")
    print(f"Debug mode: {args.debug_mode}")
    print(f"\n--- Output Configuration ---")
    print(f"Output dir: {args.output_dir}")
    print("=" * 70)
    print()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize NVML for GPU utilization monitoring
    if torch.cuda.is_available() and PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            print(f"GPU utilization monitoring enabled")
        except Exception as e:
            print(f"Warning: Failed to initialize pynvml: {e}")
            gpu_handle = None
    else:
        gpu_handle = None
    
    # Load tokenizer and model
    print(f"Loading ESM2 model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    vocab_size = tokenizer.vocab_size
    mask_token_id = tokenizer.mask_token_id
    
    # Load data first to get actual number of sequences
    print(f"Loading data from: {args.data_path}")
    sequences = load_protein_sequences(args.data_path)
    
    # Limit number of sequences if specified (for debugging)
    if args.max_sequences is not None and args.max_sequences > 0:
        sequences = sequences[:args.max_sequences]
        print(f"Limited to {len(sequences)} sequences (debug mode)")
    else:
        print(f"Loaded {len(sequences)} sequences")
    
    num_sequences = len(sequences)
    
    # Extract model name for wandb project
    esm_name = args.model_name.split('/')[-1]
    
    # Create descriptive run name with timestamp and num_sequences
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Add lora/freeze info to run name
    if args.use_lora:
        lora_info = f"lora{args.lora_rank}"
    elif args.freeze_encoder:
        lora_info = "freeze"
    else:
        lora_info = "full"
    
    run_name = f"bs{args.batch_size}_{lora_info}_lr{args.lr:.0e}_ep{args.num_epochs}_seq{num_sequences}_{timestamp}"
    
    # Initialize wandb
    wandb.init(
        entity="mmutny-eth-zurich",
        project=f"esm2-diffusion-{esm_name}",
        name=run_name,  # Custom name instead of random
        config={
            "model_name": args.model_name,
            "num_timesteps": args.num_timesteps,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "num_epochs": args.num_epochs,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "lambda_weights": args.lambda_weights,
            "freeze_encoder": args.freeze_encoder,
            "use_lora": args.use_lora,
            "lora_rank": args.lora_rank,
            "use_amp": getattr(args, 'use_amp', False),
            "debug_mode": args.debug_mode,
            "max_sequences": args.max_sequences,
            "num_sequences": num_sequences,
        },
        tags=[f"batch_size_{args.batch_size}", f"epochs_{args.num_epochs}", lora_info] + (["debug"] if args.debug_mode else [])
    )
    
    # Define custom step metrics for WandB to ensure proper X-axis alignment
    wandb.define_metric("train/global_step")
    wandb.define_metric("train/*", step_metric="train/global_step")
    wandb.define_metric("system/*", step_metric="train/global_step")
    
    model = DiscreteDiffusionESM2(
        model_name=args.model_name,
        vocab_size=vocab_size,
        num_timesteps=args.num_timesteps,
        lambda_weights=args.lambda_weights,
        freeze_encoder=args.freeze_encoder,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank
    ).to(device)
    
    dataset = ProteinDataset(sequences, tokenizer, max_length=args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    
    # Setup optimizer with warmup
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Load from checkpoint if specified
    start_epoch = 0
    if hasattr(args, 'checkpoint_path') and args.checkpoint_path:
        start_epoch, _ = load_checkpoint(args.checkpoint_path, model, optimizer, device)
        print(f"Resuming from epoch {start_epoch}")
    
    # Learning rate scheduler with warmup + cosine decay
    total_steps = len(dataloader) * args.num_epochs
    warmup_steps = min(100, total_steps // 10)  # 10% warmup
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        else:
            # Cosine decay after warmup
            progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1.0 + np.cos(np.pi * progress))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Setup mixed precision training
    use_amp = getattr(args, 'use_amp', False)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    if use_amp:
        print("Using Automatic Mixed Precision (AMP) training")
    
    # Training loop
    print("Starting training...")
    model.train()
    global_step = 0
    
    for epoch in range(args.num_epochs):
        epoch_loss = 0
        epoch_start_time = torch.cuda.Event(enable_timing=True)
        epoch_end_time = torch.cuda.Event(enable_timing=True)
        epoch_start_time.record()
        
        step_start_time = torch.cuda.Event(enable_timing=True)
        step_end_time = torch.cuda.Event(enable_timing=True)
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.num_epochs}", 
                    unit='seq', unit_scale=args.batch_size)
        
        for batch in pbar:
            step_start_time.record()
            
            optimizer.zero_grad()
            
            # Forward pass with optional mixed precision
            if use_amp:
                with torch.cuda.amp.autocast():
                    loss = diffusion_loss(model, batch, mask_token_id, device, tokenizer)
            else:
                loss = diffusion_loss(model, batch, mask_token_id, device, tokenizer)
            
            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"WARNING: NaN/Inf loss detected at step {global_step}, skipping batch")
                continue
            
            # Backward pass with optional gradient scaling
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Check for NaN gradients
            has_nan_grad = False
            for name, param in model.named_parameters():
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    print(f"WARNING: NaN/Inf gradient in {name}")
                    has_nan_grad = True
                    break
            
            if has_nan_grad:
                print(f"Skipping optimizer step due to NaN gradients")
                continue
            
            # Unscale gradients before clipping (if using AMP)
            if use_amp:
                scaler.unscale_(optimizer)
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            # Optimizer step with optional gradient scaling
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            
            scheduler.step()  # Update learning rate
            
            step_end_time.record()
            torch.cuda.synchronize()
            
            epoch_loss += loss.item()
            global_step += 1
            
            # Calculate throughput
            if global_step % args.log_interval == 0:
                step_end_time.record()
                torch.cuda.synchronize()
                step_time = step_start_time.elapsed_time(step_end_time) / 1000.0  # Convert ms to seconds
                sequences_per_sec = args.batch_size / step_time if step_time > 0 else 0
            else:
                sequences_per_sec = 0  # Don't calculate every step
            
            current_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}', 
                'lr': f'{current_lr:.2e}',
                'seq/s': f'{sequences_per_sec:.1f}'
            })
            
            # Log to wandb
            if global_step % args.log_interval == 0:
                gpu_memory_allocated = torch.cuda.memory_allocated(device) / 1024**3  # Convert to GB
                gpu_memory_reserved = torch.cuda.memory_reserved(device) / 1024**3  # Convert to GB
                gpu_memory_max = torch.cuda.max_memory_allocated(device) / 1024**3  # Peak memory
                

                # Get GPU utilization if available
                gpu_utilization = None
                gpu_memory_used = None
                gpu_memory_total = None
                if gpu_handle is not None:
                    try:
                        gpu_util = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle)
                        gpu_utilization = gpu_util.gpu  # GPU utilization percentage
                        mem_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
                        gpu_memory_used = mem_info.used / 1024**3  # Convert to GB
                        gpu_memory_total = mem_info.total / 1024**3  # Convert to GB
                        
                        # Debug print on first log
                        if global_step == args.log_interval:
                            print(f"✓ GPU monitoring active: Util={gpu_utilization}%, Mem={gpu_memory_used:.2f}/{gpu_memory_total:.2f}GB")
                    except Exception as e:
                        if global_step == args.log_interval:
                            print(f"⚠ GPU monitoring failed: {e}")
                elif global_step == args.log_interval:
                    print(f"⚠ GPU monitoring not available (gpu_handle is None)")
                
                log_dict = {
                    "train/loss": loss.item(),
                    "train/learning_rate": current_lr,
                    "train/epoch": epoch + 1,
                    "train/global_step": global_step,
                    "train/sequences_per_second": sequences_per_sec,
                    "system/gpu_memory_allocated_gb": gpu_memory_allocated,
                    "system/gpu_memory_reserved_gb": gpu_memory_reserved,
                    "system/gpu_memory_max_gb": gpu_memory_max,
                }
                
                if gpu_utilization is not None:
                    log_dict["system/gpu_utilization_percent"] = gpu_utilization
                if gpu_memory_used is not None:
                    log_dict["system/gpu_memory_used_gb"] = gpu_memory_used
                    log_dict["system/gpu_memory_total_gb"] = gpu_memory_total
                    log_dict["system/gpu_memory_percent"] = (gpu_memory_used / gpu_memory_total) * 100
                
                wandb.log(log_dict, step=global_step)
                torch.cuda.reset_peak_memory_stats(device)
        
        epoch_end_time.record()
        torch.cuda.synchronize()
        epoch_time = epoch_start_time.elapsed_time(epoch_end_time) / 1000.0  # Convert to seconds
        total_sequences = len(dataloader) * args.batch_size
        avg_sequences_per_sec = total_sequences / epoch_time if epoch_time > 0 else 0
        
        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Avg Loss: {avg_epoch_loss:.4f}, Throughput: {avg_sequences_per_sec:.1f} seq/s")
        
        # Log epoch metrics to wandb
        wandb.log({
            "train/epoch_loss": avg_epoch_loss,
            "train/epoch_sequences_per_second": avg_sequences_per_sec,
            "train/epoch_time_seconds": epoch_time,
        }, step=global_step)
        


        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            save_checkpoint(model, tokenizer, optimizer, epoch + 1, avg_epoch_loss, args.output_dir, f"checkpoint_epoch_{epoch+1}.pt")
            print(f"Checkpoint saved to {args.output_dir}")
    
    # Save final model using same format as checkpoints
    print(f"Saving final model...")
    save_checkpoint(model, tokenizer, optimizer, args.num_epochs, avg_epoch_loss, args.output_dir, 'final_model.pt')
    print(f"Training completed! Final model saved to {args.output_dir}/final_model.pt")
    
    # Cleanup NVML
    if gpu_handle is not None:
        try:
            pynvml.nvmlShutdown()
        except:
            pass
    
    # Finish wandb run
    wandb.finish()


if __name__ == '__main__':
    # Check if running via Snakemake
    if 'snakemake' in globals():
        print("Running via Snakemake workflow")
        
        log_file = snakemake.log[0]
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        log_fh = open(log_file, 'w', buffering=1)  # Line buffered
        sys.stdout = log_fh
        sys.stderr = log_fh

        model_cfg = snakemake.params.model_config
        train_cfg = snakemake.params.training_config
        
        args = argparse.Namespace(
            # Model params
            model_name=model_cfg["name"],
            num_timesteps=model_cfg["num_timesteps"],
            max_length=model_cfg["max_length"],
            lambda_weights=model_cfg["lambda_weights"],
            freeze_encoder=snakemake.params.freeze_encoder,  # Override from wildcard
            use_lora=snakemake.params.use_lora,  # Override from wildcard
            lora_rank=snakemake.params.lora_rank,  # Override from wildcard

            # Training params
            batch_size=snakemake.params.batch_size,  # Override from wildcard
            num_epochs=snakemake.params.num_epochs,  # Use debug-aware value from Snakefile
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
            grad_clip=train_cfg["grad_clip"],
            use_amp=train_cfg.get("use_amp", False),
            log_interval=train_cfg["log_interval"],
            save_interval=train_cfg["save_interval"],
            
            # Data/output
            data_path=snakemake.params.data_path,
            output_dir=snakemake.params.output_dir,
            checkpoint_path=getattr(snakemake.params, 'checkpoint_path', None),
            trust_remote_code=False,
            max_sequences=snakemake.params.max_sequences,
            debug_mode=snakemake.params.debug_mode
        )
    else:
        print("Running via command line")
        # Use argparse for command line
        parser = argparse.ArgumentParser(description='Train ESM2 with discrete diffusion')
        # Model args
        parser.add_argument('--model_name', type=str, default='facebook/esm2_t6_8M_UR50D',
                           help='ESM2 model name')
        parser.add_argument('--trust-remote-code', action='store_true', default=False,
                           help='Trust remote code (not needed for facebook models)')
        parser.add_argument('--num_timesteps', type=int, default=1000,
                           help='Number of diffusion timesteps')
        
        # Data args
        parser.add_argument('--data_path', type=str, required=True,
                           help='Path to protein sequences (FASTA or txt)')
        parser.add_argument('--max_length', type=int, default=512,
                           help='Maximum sequence length')
        parser.add_argument('--max_sequences', type=int, default=None,
                           help='Maximum number of sequences to use (for debugging)')
        
        # Training args
        parser.add_argument('--batch_size', type=int, default=8,
                           help='Batch size')
        parser.add_argument('--num_epochs', type=int, default=10,
                           help='Number of epochs')
        parser.add_argument('--lr', type=float, default=1e-4,
                           help='Learning rate')
        parser.add_argument('--weight_decay', type=float, default=0.01,
                           help='Weight decay')
        parser.add_argument('--grad_clip', type=float, default=1.0,
                           help='Gradient clipping')
        parser.add_argument('--lambda_weights', type=str, default='uniform',
                           choices=['uniform', 'snr'],
                           help='Lambda weighting type')
        parser.add_argument('--freeze_encoder', action='store_true', default=False,
                           help='Freeze ESM2 encoder (only train LM head)')
        parser.add_argument('--use_lora', action='store_true', default=False,
                           help='Use LoRA for parameter-efficient fine-tuning')
        parser.add_argument('--lora_rank', type=int, default=8,
                           help='LoRA rank (default: 8)')
        parser.add_argument('--use_amp', action='store_true', default=False,
                           help='Use automatic mixed precision (float16) training')
        parser.add_argument('--debug_mode', action='store_true', default=False,
                           help='Debug mode flag for wandb logging')
        
        # Logging args
        parser.add_argument('--output_dir', type=str, default='./checkpoints',
                           help='Output directory for checkpoints')
        parser.add_argument('--checkpoint_path', type=str, default=None,
                           help='Path to checkpoint to resume from')
        parser.add_argument('--log_interval', type=int, default=100,
                           help='Logging interval')
        parser.add_argument('--save_interval', type=int, default=1,
                           help='Checkpoint save interval (epochs)')
        
        args = parser.parse_args()
    
    main(args)
