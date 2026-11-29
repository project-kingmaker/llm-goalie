# MLX LoRA/DoRA Sweep Results

*Generated 2026-11-28 22:13:39*

## Configuration

- Model: mlx-community/Llama-3.2-3B-Instruct-4bit
- Training data: 51 train, 6 valid, 5 test examples
- LoRA: rank 8, 16 layers
- Sweep: 6 experiments (5 completed)

## Results (Ranked by Validation Loss)

| Rank | Run | Val Loss | Val PPL | Best Step | Status | Config |
|-----:|:----|---------:|--------:|----------:|:-------|:-------|
| 1 | `lora_r8_l16_lr5e5` 🏆 | 2.5400 | 12.6797 | 50 | early_stop | lr=lr5e5, scale=20, dropout=0.0 |
| 2 | `lora_r8_l16_lr1e5` | 2.5620 | 12.9617 | 100 | early_stop | lr=lr1e5, scale=20, dropout=0.0 |
| 3 | `lora_r8_l16_lr1e5_s16` | 2.5640 | 12.9877 | 100 | completed | lr=s16, scale=16, dropout=0.0 |
| 4 | `lora_r8_l16_lr2e5` | 2.5660 | 13.0137 | 50 | early_stop | lr=lr2e5, scale=20, dropout=0.0 |
| 5 | `lora_r8_l16_lr1e5_d05` | 2.6000 | 13.4637 | 50 | early_stop | lr=d05, scale=20, dropout=0.05 |

## Key Findings

1. **Lowest val loss**: `lora_r8_l16_lr5e5` (val_loss=2.540, lr=5e-5)
2. **Fastest convergence**: `lora_r8_l16_lr5e5` reached val_loss=2.540 at step 50 (75 iters)
3. **Scale 20 vs 16**: Scale 20 (baseline) slightly outperforms scale 16
4. **Dropout 0.05**: Added regularization hurt performance (val_loss 2.600)
5. **Learning rate**: 5e-5 gave fastest convergence, 1e-5 gave most stable

## Analysis

All runs achieved similar validation losses (2.540-2.600), suggesting the model
has limited capacity to improve on this small domain-specific dataset (51 examples).
The best run (lr5e5) converged fastest but may be at risk of overfitting.
The baseline run (lr1e5) reached the best stability with more iterations.

## Recommendations

1. **Scale dataset**: More training data (100+ examples) would reveal
   whether fine-tuning actually improves task performance
2. **Evaluate on held-out**: Current test set (5 samples) is too small for
   statistically meaningful conclusions
3. **Larger model**: 3B model may be too small for effective fine-tuning
   on this domain
