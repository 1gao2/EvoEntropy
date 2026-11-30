import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
import inspect
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

try:
    import logomaker
except ImportError:
    raise ImportError(
        "The logomaker package is not installed. Please install it first:\n"
        "pip install logomaker"
    )

# =========================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

from model_EvoEntropy import EvoEntropyPatchModel


plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 18


# =========================================================
# device
# =========================================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("CUDA available:", torch.cuda.is_available())
print("Visible GPU count:", torch.cuda.device_count())
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))


# =========================================================
# Parameters
# =========================================================
params = {
    # data
    "data_name": "m1A",
    "seq_len": 501,

    # Positive sample indices are 0-based, and both endpoints are inclusive
    "sample_start_idx": 0,
    "sample_end_idx": 200,

    "fasta_path": "/data/m1A/test_ref.fasta",

    # Checkpoint path
    "pth_path": "/mean_std_threshold/m1A/seed0_seq_len501_20260620_045324_best_meanstd_ga1.5_da1.5.pth",
    #"pth_path": "/mean_std_threshold/m5C/seed0_seq_len501_20260624_160232_best_meanstd_ga1.5_da1.5.pth",
    #"pth_path": "/mean_std_threshold/m7G/seed0_seq_len501_20260625_030252_best_meanstd_ga1.5_da1.5.pth",
    #"pth_path": "/mean_std_threshold//A-to-I/seed0_seq_len501_20260624_122238_best_meanstd_ga1.5_da1.5.pth",
    # Output directory
    "out_dir": "entropy_token_motif_m1A/positive_0_200",
}


# =========================================================
# Default model parameters
# Parameters stored in the checkpoint override these defaults
# =========================================================
DEFAULT_MODEL_PARAMS = {
    "seq_len": 501,
    "data_name": "m1A",

    "model_name": "evo2_7b",
    "layer_name": "blocks.28.mlp.l3",
    "freeze_evo2": True,

    "d_model": 256,
    "n_global_layers": 6,
    "n_heads": 8,
    "ff_dim": 512,
    "dropout": 0.1,
    "max_patches": 501,

    "entropy_mode": "acgt_only",
    "boundary_mode": "hybrid",

    "dynamic_threshold": True,
    "dynamic_method": "mean_std",

    "global_alpha": 1.5,
    "delta_alpha": 1.5,

    "global_quantile": 0.9,
    "delta_quantile": 0.9,

    "global_threshold": 1.1,
    "delta_threshold": 0.5,

    "min_patch_size": 2,
    "max_patch_size": 12,
}


# =========================================================
# Utility functions
# =========================================================
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def strip_module_prefix(state_dict):
    new_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[len("module."):]] = v
        else:
            new_state_dict[k] = v

    return new_state_dict


def filter_kwargs_by_signature(cls, kwargs):
    sig = inspect.signature(cls.__init__)
    valid_keys = sig.parameters.keys()

    return {
        k: v for k, v in kwargs.items()
        if k in valid_keys
    }


def center_crop_dna(seq, seq_len):
    """
    The model was trained with T, so sequences are normalized to the DNA alphabet A/T/C/G.
    """
    seq = seq.upper().replace("U", "T")

    if len(seq) > seq_len:
        start = (len(seq) - seq_len) // 2
        seq = seq[start:start + seq_len]

    if len(seq) < seq_len:
        pad_len = seq_len - len(seq)
        left = pad_len // 2
        right = pad_len - left
        seq = "A" * left + seq + "A" * right

    return seq


def read_positive_fasta(file, seq_len=501, sample_idx=0):
    """
    Read the positive sequence specified by sample_idx.
    sample_idx is 0-based.
    """
    pos_count = -1

    with open(file) as f:
        cur_label = None

        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                parts = line.split("|")
                cur_label = int(parts[1]) if len(parts) >= 2 else 0

            else:
                if cur_label == 1:
                    pos_count += 1

                    if pos_count == sample_idx:
                        seq = center_crop_dna(line, seq_len)
                        return seq, pos_count

    raise RuntimeError(
        f"Positive sample {sample_idx} was not found. "
        f"Please check the FASTA file: {file}"
    )


# =========================================================
# Load the model
# =========================================================
def build_model(model_params, device):
    model_kwargs = {
        "model_name": model_params["model_name"],
        "layer_name": model_params["layer_name"],

        "d_model": model_params["d_model"],
        "n_global_layers": model_params["n_global_layers"],
        "n_heads": model_params["n_heads"],
        "ff_dim": model_params["ff_dim"],
        "dropout": model_params["dropout"],

        "max_length": model_params["seq_len"],
        "max_patches": model_params["max_patches"],
        "freeze_evo2": model_params["freeze_evo2"],

        "entropy_mode": model_params["entropy_mode"],
        "boundary_mode": model_params["boundary_mode"],

        "global_threshold": model_params["global_threshold"],
        "delta_threshold": model_params["delta_threshold"],

        "dynamic_threshold": model_params["dynamic_threshold"],
        "dynamic_method": model_params["dynamic_method"],

        "global_alpha": model_params["global_alpha"],
        "delta_alpha": model_params["delta_alpha"],

        "global_quantile": model_params["global_quantile"],
        "delta_quantile": model_params["delta_quantile"],

        "min_patch_size": model_params["min_patch_size"],
        "max_patch_size": model_params["max_patch_size"],
    }

    model_kwargs = filter_kwargs_by_signature(
        EvoEntropyPatchModel,
        model_kwargs
    )

    init_sig = inspect.signature(EvoEntropyPatchModel.__init__)
    init_params = init_sig.parameters

    if "device" in init_params:
        model = EvoEntropyPatchModel(
            device=str(device),
            **model_kwargs
        ).to(device)

    elif "input_device" in init_params and "head_device" in init_params:
        model = EvoEntropyPatchModel(
            input_device=str(device),
            head_device=str(device),
            **model_kwargs
        )

    else:
        model = EvoEntropyPatchModel(
            **model_kwargs
        ).to(device)

    return model


def load_model_from_pth(pth_path, device):
    ckpt = torch.load(
        pth_path,
        map_location=device,
        weights_only=False
    )

    model_params = DEFAULT_MODEL_PARAMS.copy()

    if isinstance(ckpt, dict) and "params" in ckpt:
        model_params.update(ckpt["params"])

    model = build_model(model_params, device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    state_dict = strip_module_prefix(state_dict)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model, model_params


# =========================================================
# Core routine: extract entropy-segmented tokens and motifs
# =========================================================
def analyze_entropy_tokens(model, seq, seq_len=501):
    """
    Returns:
        pred_prob
        entropy_map
        patch_spans
        token_actual_prob
        token_max_prob
        input_ids
        valid_len
    """
    model.eval()

    with torch.no_grad():
        input_ids, valid_lengths = model._batch_tokenize(
            [seq],
            max_length=seq_len
        )

        logits, hidden = model._run_evo2(input_ids)

        # Key modification 1:
        # Evo2 logits may use bfloat16; convert them to float32 before softmax and NumPy conversion
        logits = logits.float()

        entropy_map = model._compute_next_token_entropy(
            logits,
            valid_lengths
        )

        # Key modification 2:
        # Convert entropy_map to float32 to avoid bfloat16 errors during subsequent NumPy conversion
        entropy_map = entropy_map.float()

        patch_spans_batch = model._build_patch_list(
            entropy_map,
            valid_lengths
        )

        pred_prob = model(
            [seq],
            max_length=seq_len
        ).view(-1).float().item()

    L = int(valid_lengths[0].item())

    logits_1 = logits[0, :L, :].float()
    probs_1 = torch.softmax(logits_1, dim=-1).float()

    input_ids_1 = input_ids[0, :L]

    # token_actual_prob[i]:
    # Probability of the actual token at position i conditioned on the preceding position.
    # Position i=0 has no preceding context and is therefore assigned NaN.
    token_actual_prob = torch.full(
        (L,),
        float("nan"),
        device=logits.device,
        dtype=torch.float32
    )

    for i in range(1, L):
        true_token_id = int(input_ids_1[i].item())
        token_actual_prob[i] = probs_1[i - 1, true_token_id].float()

    token_max_prob = probs_1.max(dim=-1).values.float()

    return {
        "pred_prob": pred_prob,

        # Key modification 3:
        # Convert every tensor to float before converting it to NumPy
        "entropy_map": entropy_map[0, :L].detach().float().cpu().numpy(),
        "patch_spans": patch_spans_batch[0],
        "token_actual_prob": token_actual_prob.detach().float().cpu().numpy(),
        "token_max_prob": token_max_prob.detach().float().cpu().numpy(),
        "input_ids": input_ids_1.detach().cpu().numpy(),
        "valid_len": L,
    }


def build_token_and_patch_tables(seq, analysis):
    entropy = analysis["entropy_map"]
    token_actual_prob = analysis["token_actual_prob"]
    token_max_prob = analysis["token_max_prob"]
    input_ids = analysis["input_ids"]
    spans = analysis["patch_spans"]
    pred_prob = analysis["pred_prob"]
    L = analysis["valid_len"]

    seq = seq[:L]
    seq_rna = seq.replace("T", "U")

    token_rows = []
    patch_rows = []

    # Map each position to its corresponding motif
    pos_to_motif = np.full(L, -1, dtype=int)

    for motif_id, (s, e) in enumerate(spans):
        pos_to_motif[s:e] = motif_id

        motif_seq = seq_rna[s:e]

        cur_prob = token_actual_prob[s:e]
        valid_prob = cur_prob[~np.isnan(cur_prob)]

        if len(valid_prob) > 0:
            motif_prob = float(np.mean(valid_prob))
            motif_prob_min = float(np.min(valid_prob))
            motif_prob_max = float(np.max(valid_prob))
        else:
            motif_prob = float("nan")
            motif_prob_min = float("nan")
            motif_prob_max = float("nan")

        motif_entropy = float(np.mean(entropy[s:e]))
        motif_max_prob = float(np.mean(token_max_prob[s:e]))

        patch_rows.append({
            "motif_id": motif_id,
            "start": s,
            "end": e,
            "length": e - s,
            "motif_sequence": motif_seq,
            "motif_prob_mean": motif_prob,
            "motif_prob_min": motif_prob_min,
            "motif_prob_max": motif_prob_max,
            "motif_entropy_mean": motif_entropy,
            "motif_next_max_prob_mean": motif_max_prob,
            "pred_prob": pred_prob,
        })

    for i in range(L):
        token_rows.append({
            "position": i,
            "base": seq_rna[i] if i < len(seq_rna) else "N",
            "token_id": int(input_ids[i]),
            "motif_id": int(pos_to_motif[i]),
            "token_actual_prob": float(token_actual_prob[i]) if not np.isnan(token_actual_prob[i]) else np.nan,
            "token_max_prob": float(token_max_prob[i]),
            "token_entropy": float(entropy[i]),
            "pred_prob": pred_prob,
        })

    token_df = pd.DataFrame(token_rows)
    patch_df = pd.DataFrame(patch_rows)

    return token_df, patch_df


# =========================================================
# Plotting functions
# =========================================================
def normalize_score(x, eps=1e-8):
    x = np.asarray(x, dtype=float)
    valid = ~np.isnan(x)

    out = np.zeros_like(x, dtype=float)

    if valid.sum() == 0:
        return out

    xmin = np.nanmin(x)
    xmax = np.nanmax(x)

    if abs(xmax - xmin) < eps:
        out[valid] = 1.0
    else:
        out[valid] = (x[valid] - xmin) / (xmax - xmin + eps)

    return out


def plot_motif_logo_by_prob(seq, patch_df, out_prefix):
    """
    Plot a sequence-wide motif logo using motif_prob_mean as the height of each base within a motif.
    """
    seq_rna = seq.replace("T", "U")
    L = len(seq_rna)

    score_per_pos = np.zeros(L, dtype=float)

    for _, row in patch_df.iterrows():
        s = int(row["start"])
        e = int(row["end"])
        score = row["motif_prob_mean"]

        if pd.isna(score):
            score = 0.0

        score_per_pos[s:e] = float(score)

    # Normalize to [0, 1] to make differences in logo height more visible
    score_norm = normalize_score(score_per_pos)

    mat = np.zeros((L, 4), dtype=float)

    base_to_idx = {
        "A": 0,
        "U": 1,
        "C": 2,
        "G": 3,
    }

    for i, b in enumerate(seq_rna):
        if b in base_to_idx:
            mat[i, base_to_idx[b]] = score_norm[i]

    df_logo = pd.DataFrame(
        mat,
        columns=["A", "U", "C", "G"]
    )

    color_scheme = {
        "A": "red",
        "U": "green",
        "C": "blue",
        "G": "orange",
    }

    fig_width = max(20, L / 12)

    plt.figure(figsize=(fig_width, 4))
    ax = plt.gca()

    logomaker.Logo(
        df_logo,
        ax=ax,
        color_scheme=color_scheme
    )

    ax.set_title("Entropy-split Motif Logo Weighted by Motif Probability")
    ax.set_xlabel("Position")
    ax.set_ylabel("Normalized motif probability")

    # Draw motif boundaries
    for _, row in patch_df.iterrows():
        s = int(row["start"])
        ax.axvline(s, color="gray", linestyle="--", linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_prefix + "_motif_logo_prob.svg")
    plt.savefig(out_prefix + "_motif_logo_prob.png", dpi=300)
    plt.close()


def plot_entropy_boundary(token_df, patch_df, out_prefix):
    x = token_df["position"].values
    entropy = token_df["token_entropy"].values
    prob = token_df["token_actual_prob"].values

    plt.figure(figsize=(18, 5))

    plt.plot(x, entropy, linewidth=1.6, label="Token entropy")
    plt.plot(x, prob, linewidth=1.2, alpha=0.8, label="Actual token probability")

    for _, row in patch_df.iterrows():
        s = int(row["start"])
        plt.axvline(s, color="gray", linestyle="--", linewidth=0.6, alpha=0.6)

    plt.xlabel("Position")
    plt.ylabel("Value")
    plt.title("Entropy-based Token Splitting Boundaries")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(out_prefix + "_entropy_boundary.svg")
    plt.savefig(out_prefix + "_entropy_boundary.png", dpi=300)
    plt.close()


def plot_patch_block_map(patch_df, seq_len, out_prefix):
    """
    Represent each patch or motif as a block colored by motif_prob_mean.
    """
    scores = patch_df["motif_prob_mean"].values.astype(float)
    scores_norm = normalize_score(scores)

    cmap = plt.get_cmap("viridis")

    plt.figure(figsize=(18, 3))
    ax = plt.gca()

    for i, row in patch_df.iterrows():
        s = int(row["start"])
        e = int(row["end"])
        motif_id = int(row["motif_id"])
        score = scores_norm[i]

        rect = Rectangle(
            (s, 0),
            e - s,
            1,
            facecolor=cmap(score),
            edgecolor="black",
            linewidth=0.5
        )

        ax.add_patch(rect)

        if e - s >= 4:
            ax.text(
                (s + e) / 2,
                0.5,
                str(motif_id),
                ha="center",
                va="center",
                fontsize=8,
                color="white"
            )

    ax.set_xlim(0, seq_len)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Position")
    ax.set_title("Entropy-split Motif Blocks Colored by Motif Probability")

    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_array(scores)
    cbar = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Motif probability")

    plt.tight_layout()
    plt.savefig(out_prefix + "_motif_blocks.svg")
    plt.savefig(out_prefix + "_motif_blocks.png", dpi=300)
    plt.close()


# =========================================================
# main
# =========================================================
def process_positive_sample(model, seq_len, sample_idx):
    """
    Analyze one positive sample using a 0-based sample_idx.
    """
    seq, real_idx = read_positive_fasta(
        params["fasta_path"],
        seq_len=seq_len,
        sample_idx=sample_idx
    )

    print(
        f"\nProcessing positive sample_idx={real_idx}"
    )
    print(f"Sequence length: {len(seq)}")

    analysis = analyze_entropy_tokens(
        model=model,
        seq=seq,
        seq_len=seq_len
    )

    token_df, patch_df = build_token_and_patch_tables(
        seq=seq,
        analysis=analysis
    )

    out_prefix = os.path.join(
        params["out_dir"],
        f"positive_{sample_idx:03d}"
    )

    token_csv = out_prefix + "_token_level.csv"
    patch_csv = out_prefix + "_entropy_motifs.csv"

    token_df.to_csv(token_csv, index=False)
    patch_df.to_csv(patch_csv, index=False)

    print("Prediction probability:", analysis["pred_prob"])
    print("Valid token length:", analysis["valid_len"])
    print("Number of entropy motifs:", len(patch_df))

    print("First 20 entropy motifs:")
    print(
        patch_df[
            [
                "motif_id",
                "start",
                "end",
                "length",
                "motif_sequence",
                "motif_prob_mean",
                "motif_entropy_mean",
            ]
        ].head(20).to_string(index=False)
    )

    plot_motif_logo_by_prob(
        seq=seq,
        patch_df=patch_df,
        out_prefix=out_prefix
    )

    plot_entropy_boundary(
        token_df=token_df,
        patch_df=patch_df,
        out_prefix=out_prefix
    )

    plot_patch_block_map(
        patch_df=patch_df,
        seq_len=analysis["valid_len"],
        out_prefix=out_prefix
    )

    print("Saved files:")
    print(token_csv)
    print(patch_csv)
    print(out_prefix + "_motif_logo_prob.svg")
    print(out_prefix + "_entropy_boundary.svg")
    print(out_prefix + "_motif_blocks.svg")

    return {
        "sample_idx": real_idx,
        "pred_prob": analysis["pred_prob"],
        "valid_token_length": analysis["valid_len"],
        "num_entropy_motifs": len(patch_df),
    }


def main():
    set_seed(0)

    sample_start_idx = int(params["sample_start_idx"])
    sample_end_idx = int(params["sample_end_idx"])

    if sample_start_idx < 0:
        raise ValueError("sample_start_idx must be greater than or equal to 0.")

    if sample_end_idx < sample_start_idx:
        raise ValueError(
            "sample_end_idx must be greater than or equal to sample_start_idx."
        )

    os.makedirs(params["out_dir"], exist_ok=True)

    print("\nFASTA:", params["fasta_path"])
    print("PTH:", params["pth_path"])
    print("Output dir:", params["out_dir"])
    print(
        f"Positive sample_idx range: "
        f"{sample_start_idx}-{sample_end_idx} (0-based, inclusive)"
    )

    # Load the model once, then process all positive samples in a loop
    model, loaded_params = load_model_from_pth(
        params["pth_path"],
        device=device
    )

    seq_len = int(loaded_params.get("seq_len", params["seq_len"]))

    print("\nLoaded model params:")
    for k in [
        "seq_len",
        "data_name",
        "entropy_mode",
        "boundary_mode",
        "dynamic_threshold",
        "dynamic_method",
        "global_alpha",
        "delta_alpha",
        "global_quantile",
        "delta_quantile",
        "global_threshold",
        "delta_threshold",
        "min_patch_size",
        "max_patch_size",
    ]:
        if k in loaded_params:
            print(f"{k}: {loaded_params[k]}")

    summary_rows = []

    for sample_idx in range(sample_start_idx, sample_end_idx + 1):
        summary = process_positive_sample(
            model=model,
            seq_len=seq_len,
            sample_idx=sample_idx
        )
        summary_rows.append(summary)

    summary_csv = os.path.join(
        params["out_dir"],
        f"positive_{sample_start_idx}_{sample_end_idx}_summary.csv"
    )
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    print("\nAll samples completed.")
    print("Summary file:", summary_csv)


if __name__ == "__main__":
    main()
