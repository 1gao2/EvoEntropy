# EvoEntropy
<<<<<<< HEAD
v1.0
=======

EvoEntropy is an RNA modification prediction framework that uses next-token entropy from a frozen Evo2 genomic language model to divide nucleotide sequences into compact, motif-like units. Each unit is encoded by a local CNN–BiLSTM module with attention pooling, and the resulting representations are integrated by a global Transformer for binary classification. The repository also includes a script for inspecting entropy-derived motif boundaries and generating motif visualizations.

## Project structure

```text
EvoEntropy/
├── data/                           # Training, validation, and test datasets
│   └── <dataset>/
│       ├── train_ref.fasta
│       ├── valid_ref.fasta
│       └── test_ref.fasta
├── pth/                            # Trained checkpoints for 501-nt inputs
│   ├── mean_std_threshold/
│   └── quantile_threshold/
├── model_EvoEntropy.py             # EvoEntropy model and entropy token merging
├── train_model.py                  # Training, validation, and testing
├── draw_entropy_token_motif.py     # Motif extraction and visualization
└── README.md
```

Supported dataset names in the experiments are `m1A`, `m5C`, `m7G`, and `A-to-I`.

## Environment

The code was developed and tested using:

- Python 3.11.15
- PyTorch 2.8.0
- CUDA-enabled NVIDIA GPU

The training script requires CUDA. The Evo2 7B backbone also requires substantial GPU memory.

Install the main Python dependencies with:

```bash
pip install torch==2.8.0
pip install numpy pandas scikit-learn tqdm matplotlib logomaker
pip install flash-attn==2.8.0.post2 --no-build-isolation
pip install evo2
```

Install a PyTorch build compatible with your CUDA environment before installing FlashAttention. For alternative installation options and current system requirements, refer to the official Evo2 repository.

## Data format

Each dataset must contain predefined training, validation, and test FASTA files. Every record consists of one header line and one sequence line:

```text
>chr1:123456|1|optional_metadata
ACGTACGTACGT...
>chr1:654321|0|optional_metadata
TGCATGCATGCA...
```

The second field in each header is the binary label:

- `1`: positive modification site
- `0`: negative site

Sequences longer than the configured input length are center-cropped. The supplied training configuration uses 501-nt sequences.

The current training script reads data from the absolute path `/data/<dataset>/`. To use the `data/` directory inside this project, change the following line in `train_model.py`:

```python
base_path = f"/data/{params['data_name']}"
```

to:

```python
base_path = os.path.join("data", params["data_name"])
```

## Model configuration

The default experiment configuration in `train_model.py` uses the frozen `evo2_7b` backbone and extracts representations from `blocks.28.mlp.l3`. The downstream model uses a 256-dimensional representation, six global Transformer layers, eight attention heads, a feed-forward dimension of 512, and dropout of 0.1. Before training, edit the `params` dictionary in `train_model.py` as needed. The script supports fixed thresholds and the two adaptive strategies below.

To select a physical GPU, update `CUDA_VISIBLE_DEVICES` near the beginning of the script. The selected device is then exposed to PyTorch as `cuda:0`.

### Entropy segmentation strategies

Let $H_t$ be the next-token entropy at position $t$, computed from Evo2 probabilities renormalized over A, C, G, and T. For $t \ge 2$, the local change is $\Delta_t = H_t - H_{t-1}$. EvoEntropy proposes a cut **after position $t$** if $H_t > \tau_g$ **or** $\Delta_t > \tau_d$.

Both strategies compute thresholds separately for each sequence. The global threshold uses the full entropy profile $H$. The local threshold uses only the positive increments $\Delta^+$. If there are no positive increments, only the global rule applies. EvoEntropy filters nearby candidate cuts, then merges short spans and splits long ones to keep tokens between 2 and 12 nt.

| Strategy | Global threshold $\tau_g$ | Local threshold $\tau_d$ | Selected parameters | Tokens retained on m¹A |
| --- | --- | --- | --- | --- |
| Mean–standard deviation | $\mu(H) + \alpha_g\sigma(H)$ | $\mu(\Delta^+) + \alpha_d\sigma(\Delta^+)$ | $\alpha_g = \alpha_d = 1.5$ | 11.28% |
| Quantile | $Q_{q_g}(H)$ | $Q_{q_d}(\Delta^+)$ | $q_g = q_d = 0.9$ | 13.94% |

In the m¹A comparison (Figure 4 of the manuscript), thresholds set 1.5 standard deviations above their respective means achieved 88.42% accuracy and lay on the accuracy–retention Pareto frontier. Using the 90th percentile of each distribution gave the best trade-off among the quantile settings tested.

## Training and evaluation

Run:

```bash
python train_model.py
```

The model is optimized with binary cross-entropy loss and Adam. Training uses early stopping based on validation accuracy. The script reports ACC, balanced accuracy, sensitivity, specificity, MCC, and AUC for the validation and test sets.

Generated files are stored as follows:

```text
results/<threshold_method>/<dataset>/   # Training logs
save/<threshold_method>/<dataset>/      # Best checkpoints
```

Each final checkpoint contains the model state, training configuration, best validation and corresponding test results, and token-compression statistics.

### Trained checkpoints

All eight checkpoints use seed `0` and 501-nt inputs. For each strategy, the same parameter pair is used for all four datasets. In the filenames, `ga1.5_da1.5` records the global and local standard-deviation multipliers, and `gq0.9_dq0.9` records the corresponding quantiles.

| Checkpoint directory | Weights by RNA modification |
| --- | --- |
| `pth/mean_std_threshold/` | [A-to-I](pth/mean_std_threshold/A-to-I_seed0_seq_len501_best_meanstd_ga1.5_da1.5.pth) · [m1A](pth/mean_std_threshold/m1A_seed0_seq_len501_best_meanstd_ga1.5_da1.5.pth) · [m5C](pth/mean_std_threshold/m5C_seed0_seq_len501_best_meanstd_ga1.5_da1.5.pth) · [m7G](pth/mean_std_threshold/m7G_seed0_seq_len501_best_meanstd_ga1.5_da1.5.pth) |
| `pth/quantile_threshold/` | [A-to-I](pth/quantile_threshold/A-to-I_seed0_seq_len501_best_quantile_gq0.9_dq0.9.pth) · [m1A](pth/quantile_threshold/m1A_seed0_seq_len501_best_quantile_gq0.9_dq0.9.pth) · [m5C](pth/quantile_threshold/m5C_seed0_seq_len501_best_quantile_gq0.9_dq0.9.pth) · [m7G](pth/quantile_threshold/m7G_seed0_seq_len501_best_quantile_gq0.9_dq0.9.pth) |

## Entropy-derived motif analysis

Before running `draw_entropy_token_motif.py`, configure the following fields in its `params` dictionary:

```python
"data_name": "m1A",
"sample_start_idx": 0,
"sample_end_idx": 200,
"fasta_path": "data/m1A/test_ref.fasta",
"pth_path": "pth/mean_std_threshold/m1A_seed0_seq_len501_best_meanstd_ga1.5_da1.5.pth",
"out_dir": "entropy_token_motif_m1A/positive_0_200",
```

To analyze the same m1A records with quantile segmentation, set `pth_path` to `pth/quantile_threshold/m1A_seed0_seq_len501_best_quantile_gq0.9_dq0.9.pth`. The script reads the segmentation parameters from the selected checkpoint.

Sample indices refer only to positive FASTA records, are zero-based, and include both endpoints.

Then run:

```bash
python draw_entropy_token_motif.py
```

For each selected positive sample, the script produces:

- token-level entropy and probability values (`*_token_level.csv`);
- entropy-derived motif coordinates and scores (`*_entropy_motifs.csv`);
- a probability-weighted motif logo (`*_motif_logo_prob.svg` and `.png`);
- an entropy-boundary plot (`*_entropy_boundary.svg` and `.png`);
- an entropy-derived motif-block map (`*_motif_blocks.svg` and `.png`).

A summary CSV is also generated for the complete selected sample range.

## Reproducibility notes

- Use the same fixed random seed for all compared experiments.
- Keep the Evo2 backbone frozen when reproducing the reported configuration.
- Use the checkpoint-stored parameters when generating motif visualizations.
- The first execution of Evo2 may download pretrained model weights; ensure that the model cache is accessible and sufficient storage is available.
>>>>>>> b2b7c65 (Add EvoEntropy source code)
