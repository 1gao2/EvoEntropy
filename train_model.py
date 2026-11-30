import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"

import time
import copy
import random
import datetime
import inspect
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from sklearn.metrics import (
    auc,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from torch.utils.data import Dataset, DataLoader

from model_EvoEntropy import EvoEntropyPatchModel


# =========================================================
# 1. device
# =========================================================
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. This script requires a GPU.")

# Since CUDA_VISIBLE_DEVICES="0" is set above,
# the program only sees one logical GPU: cuda:0
device = torch.device("cuda:0")

print("Visible GPU count:", torch.cuda.device_count())
print("Using device:", device)


# =========================================================
# 2. utils
# =========================================================
def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def read_fasta(file, seq_len=None):
    """
    Read a FASTA file containing positive and negative samples.

    FASTA header format:
        >chr:start|label|other

    label:
        0 indicates negative sample
        1 indicates positive sample
    """
    seq, label = [], []

    with open(file) as f:
        cur_label = None

        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                parts = line.split("|")

                if len(parts) >= 2:
                    cur_label = int(parts[1])
                else:
                    raise ValueError(f"FASTA header mistake: {line}")

            else:
                sequence = line.upper().replace("U", "T")

                # Center-crop the sequence to the specified length
                if seq_len is not None and len(sequence) > seq_len:
                    start = (len(sequence) - seq_len) // 2
                    sequence = sequence[start:start + seq_len]

                seq.append(sequence)
                label.append(cur_label)

    return seq, label

def read_csv(file_path, seq_len):
    df = pd.read_csv(file_path)

    seqs = df["sequence_2001bp"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    processed_seqs = []

    for seq in seqs:
        seq = seq.upper().replace("U", "T")

        # If the sequence length exceeds seq_len, perform center cropping
        if len(seq) > seq_len:
            start = (len(seq) - seq_len) // 2
            seq = seq[start:start + seq_len]

        processed_seqs.append(seq)

    return processed_seqs, labels


class MyDataSet(Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label

    def __getitem__(self, idx):
        return self.data[idx], self.label[idx]

    def __len__(self):
        return len(self.data)


def collate_fn(batch):
    """
    The current model directly accepts a list of sequences,
    so this function returns:
    - seqs: List[str]
    - labels: FloatTensor [B]
    """

    seqs, labels = zip(*batch)

    labels = torch.tensor(labels, dtype=torch.float32)

    return list(seqs), labels

def get_threshold_method_name(params):
    """
    Return only the threshold method name for folder paths:
    fixed_threshold / quantile_threshold / mean_std_threshold
    """
    if not params.get("dynamic_threshold", False):
        return "fixed_threshold"

    dynamic_method = params.get("dynamic_method", "unknown")

    if dynamic_method == "quantile":
        return "quantile_threshold"
    elif dynamic_method == "mean_std":
        return "mean_std_threshold"
    else:
        return f"{dynamic_method}_threshold"


def get_threshold_file_tag(params):
    """
    Return the experiment name with specific parameters,
    used for log and pth file names.
    """
    if not params.get("dynamic_threshold", False):
        return (
            f"fixed_"
            f"gt{params['global_threshold']}_"
            f"dt{params['delta_threshold']}"
        )

    dynamic_method = params.get("dynamic_method", "unknown")

    if dynamic_method == "quantile":
        return (
            f"quantile_"
            f"gq{params['global_quantile']}_"
            f"dq{params['delta_quantile']}"
        )

    elif dynamic_method == "mean_std":
        return (
            f"meanstd_"
            f"ga{params['global_alpha']}_"
            f"da{params['delta_alpha']}"
        )

    else:
        return f"dynamic_{dynamic_method}"

def to_log(log, params, start_time):
    seq_len = params["seq_len"]
    seed = params["seed"]

    threshold_method = get_threshold_method_name(params)
    threshold_tag = get_threshold_file_tag(params)

    log_dir = f"results/{threshold_method}/{params['data_name']}"
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(
        log_dir,
        f"train_seed{seed}_seq_len{seq_len}_{start_time}_{threshold_tag}.log"
    )

    with open(log_path, "a+", encoding="utf-8") as f:
        f.write(log + "\n")

def log_params(params, start_time):
    lines = []
    lines.append("=" * 30 + " PARAMS " + "=" * 30)

    for k, v in params.items():
        lines.append(f"{k}: {v}")

    lines.append("=" * 70)

    param_text = "\n".join(lines)

    to_log(param_text, params, start_time)
    print(param_text)


# =========================================================
# 3. metric
# =========================================================
def calculate_metric(pred_prob, label_pred, label_real):
    test_num = len(label_real)

    tp = fp = tn = fn = 0

    for i in range(test_num):
        if label_real[i] == 1:
            if label_pred[i] == 1:
                tp += 1
            else:
                fn += 1
        else:
            if label_pred[i] == 0:
                tn += 1
            else:
                fp += 1

    ACC = float(tp + tn) / test_num if test_num > 0 else 0.0

    Sensitivity = float(tp) / (tp + fn) if (tp + fn) > 0 else 0.0
    Specificity = float(tn) / (tn + fp) if (tn + fp) > 0 else 0.0

    if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) == 0:
        MCC = 0.0
    else:
        MCC = float(tp * tn - fp * fn) / np.sqrt(
            float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        )

    if len(set(label_real)) < 2:
        FPR, TPR, AUC = [0.0, 1.0], [0.0, 1.0], 0.0
        recall, precision, AP = [0.0, 1.0], [1.0, 0.0], 0.0
    else:
        FPR, TPR, _ = roc_curve(label_real, pred_prob, pos_label=1)
        AUC = auc(FPR, TPR)

        precision, recall, _ = precision_recall_curve(
            label_real,
            pred_prob,
            pos_label=1
        )
        AP = average_precision_score(label_real, pred_prob)

    BACC = 0.5 * Sensitivity + 0.5 * Specificity

    performance = [
        ACC,
        BACC,
        Sensitivity,
        Specificity,
        MCC,
        AUC
    ]

    roc_data = [FPR, TPR, AUC]
    prc_data = [recall, precision, AP]

    return performance, roc_data, prc_data


def evaluate(data_iter, net):
    net.eval()

    pred_prob = []
    label_real = []

    with torch.no_grad():
        for seqs, labels in data_iter:
            labels = labels.to(device)

            outputs = net(seqs)  # [B]
            outputs = outputs.view(-1)

            pred_prob.extend(outputs.detach().cpu().numpy().tolist())
            label_real.extend(labels.detach().cpu().numpy().tolist())

    label_pred = (np.array(pred_prob) > 0.5).astype(int).tolist()

    performance, roc_data, prc_data = calculate_metric(
        pred_prob,
        label_pred,
        label_real
    )

    return performance, roc_data, prc_data


# =========================================================
# 4. model
# =========================================================
def filter_kwargs_by_signature(cls, kwargs):
    """
    Automatically filter parameters based on the model __init__ signature.

    Even if some parameters are temporarily unavailable in the model file,
    extra arguments will not cause initialization errors.
    """
    init_sig = inspect.signature(cls.__init__)
    init_params = init_sig.parameters

    filtered = {}

    for k, v in kwargs.items():
        if k in init_params:
            filtered[k] = v

    return filtered


def build_model(params):
    """
    Build EvoEntropyPatchModel.

    Two interfaces are supported:
    1. Single-device interface:
        device="cuda:0"

    2. Dual-device interface:
        input_device="cuda:0", head_device="cuda:0"

    This script currently enforces single-device execution.
    """

    init_sig = inspect.signature(EvoEntropyPatchModel.__init__)
    init_params = init_sig.parameters

    common_kwargs = dict(
        # backbone
        model_name=params["model_name"],
        layer_name=params["layer_name"],

        # model structure
        d_model=params["d_model"],
        n_global_layers=params["n_global_layers"],
        n_heads=params["n_heads"],
        ff_dim=params["ff_dim"],
        dropout=params["dropout"],

        # length and patch
        max_length=params["seq_len"],
        max_patches=params["max_patches"],
        freeze_evo2=params["freeze_evo2"],

        # entropy
        entropy_mode=params["entropy_mode"],
        boundary_mode=params["boundary_mode"],

        # fallback fixed thresholds
        global_threshold=params["global_threshold"],
        delta_threshold=params["delta_threshold"],

        # dynamic entropy splitting
        dynamic_threshold=params["dynamic_threshold"],
        dynamic_method=params["dynamic_method"],
        global_alpha=params["global_alpha"],
        delta_alpha=params["delta_alpha"],
        global_quantile=params["global_quantile"],
        delta_quantile=params["delta_quantile"],

        # patch size
        min_patch_size=params["min_patch_size"],
        max_patch_size=params["max_patch_size"],
    )

    common_kwargs = filter_kwargs_by_signature(
        EvoEntropyPatchModel,
        common_kwargs
    )

    if "device" in init_params:
        model = EvoEntropyPatchModel(
            device=device,
            **common_kwargs
        ).to(device)

        print("Model initialized in single-device mode.")

    elif "input_device" in init_params and "head_device" in init_params:
        model = EvoEntropyPatchModel(
            input_device="cuda:0",
            head_device="cuda:0",
            **common_kwargs
        )

        print("Loaded dual-device model interface, but forced to single-device cuda:0.")

    else:
        raise RuntimeError(
            "Unable to recognize the initialization interface of EvoEntropyPatchModel."
        )

    return model


def collect_token_stats(data_iter, net, params, include_cls=True):
    """
    Calculate token retention ratio and compression ratio after entropy-based segmentation.

    include_cls=True:
        keep_ratio = avg_global_tokens / avg_original_with_cls_tokens
        CLS + patch tokens  vs  CLS + original tokens

    include_cls=False:
        keep_ratio = avg_patch_tokens / avg_original_tokens
        patch tokens  vs  original tokens
    """
    net.eval()

    total_samples = 0
    original_sum = 0.0
    original_with_cls_sum = 0.0
    patch_sum = 0.0
    global_sum = 0.0

    with torch.no_grad():
        for seqs, labels in data_iter:
            outputs, token_stats = net(
                seqs,
                max_length=params["seq_len"],
                record_tokens=True
            )

            original_tokens = token_stats["original_tokens"].detach().float().cpu()
            patch_tokens = token_stats["patch_tokens"].detach().float().cpu()
            global_tokens = token_stats["global_tokens"].detach().float().cpu()

            batch_size = original_tokens.numel()
            total_samples += batch_size

            original_sum += original_tokens.sum().item()
            original_with_cls_sum += (original_tokens + 1.0).sum().item()
            patch_sum += patch_tokens.sum().item()
            global_sum += global_tokens.sum().item()

    if total_samples == 0:
        return None

    avg_original_tokens = original_sum / total_samples
    avg_original_with_cls_tokens = original_with_cls_sum / total_samples
    avg_patch_tokens = patch_sum / total_samples
    avg_global_tokens = global_sum / total_samples

    if include_cls:
        keep_ratio = (
            avg_global_tokens / avg_original_with_cls_tokens
            if avg_original_with_cls_tokens > 0 else 0.0
        )
    else:
        keep_ratio = (
            avg_patch_tokens / avg_original_tokens
            if avg_original_tokens > 0 else 0.0
        )

    reduction_ratio = 1.0 - keep_ratio

    return {
        "avg_original_tokens": avg_original_tokens,
        "avg_original_with_cls_tokens": avg_original_with_cls_tokens,
        "avg_patch_tokens": avg_patch_tokens,
        "avg_global_tokens": avg_global_tokens,
        "keep_ratio": keep_ratio,
        "reduction_ratio": reduction_ratio,
    }


# =========================================================
# 5. train
# =========================================================
def train_model(train_loader, valid_loader, test_loader, params):
    start_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    log_params(params, start_time)

    model = build_model(params)

    optimizer = optim.Adam(
        model.parameters(),
        lr=params["lr"],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=params["weight_decay"]
    )

    criterion = nn.BCELoss()

    best_acc = 0.0
    patience = params["patience"]
    now_epoch = 0
    best_model_state = None
    best_epoch = 0
    best_valid_performance = None

    threshold_method = get_threshold_method_name(params)
    threshold_tag = get_threshold_file_tag(params)

    save_dir = f"save/{threshold_method}/{params['data_name']}"
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(
        save_dir,
        f"seed{params['seed']}_seq_len{params['seq_len']}_{start_time}_best_{threshold_tag}.pth"
    )

    for epoch in range(params["epoch"]):
        model.train()

        loss_ls = []
        t0 = time.time()

        for seqs, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1} Training",
            unit="batch"
        ):
            labels = labels.to(device)

            outputs = model(seqs)  # [B]
            outputs = outputs.view(-1)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_ls.append(loss.item())

        train_performance, _, _ = evaluate(train_loader, model)
        valid_performance, _, _ = evaluate(valid_loader, model)
        test_performance, _, _ = evaluate(test_loader, model)

        results = f"\nepoch: {epoch + 1}, loss: {np.mean(loss_ls):.5f}\n"
        results += f"Train ACC: {train_performance[0]:.4f}, time: {time.time() - t0:.2f}s"

        results += (
            "\n" + "=" * 16 + f" Valid Performance. Epoch[{epoch + 1}] " + "=" * 16
            + "\n[ACC,\tBACC,\tSE,\t\tSP,\t\tMCC,\tAUC]\n"
            + "{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f}".format(*valid_performance)
            + "\n" + "=" * 60
        )

        print(results)
        to_log(results, params, start_time)

        test_results = (
            "\n" + "=" * 16 + f" Test Performance. Epoch[{epoch + 1}] " + "=" * 16
            + "\n[ACC,\tBACC,\tSE,\t\tSP,\t\tMCC,\tAUC]\n"
            + "{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f}".format(*test_performance)
            + "\n" + "=" * 60
        )

        print(test_results)
        to_log(test_results, params, start_time)

        valid_acc = valid_performance[0]

        if valid_acc > best_acc:
            best_acc = valid_acc
            best_epoch = epoch + 1
            now_epoch = 0

            best_model_state = copy.deepcopy(model.state_dict())
            best_valid_performance = copy.deepcopy(valid_performance)

            torch.save(
                {
                    "state_dict": best_model_state,
                    "best_acc": best_acc,
                    "best_epoch": best_epoch,
                    "params": params,
                },
                save_path
            )

            save_info = (
                f"\nBest model updated.\n"
                f"Best epoch: {best_epoch}\n"
                f"Best valid ACC: {best_acc:.4f}\n"
                f"Saved to: {save_path}\n"
            )

            print(save_info)
            to_log(save_info, params, start_time)

        else:
            now_epoch += 1
            early_info = f"now early stop target = {now_epoch}"
            print(early_info)
            to_log(early_info, params, start_time)

        if now_epoch > patience:
            stop_info = "\nearly stop!!!"
            print(stop_info)
            to_log(stop_info, params, start_time)

            break

    # =====================================================
    # Load the best valid model, perform final evaluation on the test set,
    # and save the best metrics and token compression statistics at the end of the log file
    # =====================================================
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

        # Test performance corresponding to the best validation epoch
        best_test_performance, _, _ = evaluate(test_loader, model)

        # Evaluate token compression ratio on test set with the best valid model.
        token_stats = collect_token_stats(
            test_loader,
            model,
            params,
            include_cls=True
        )

        # Prevent missing validation metrics in extreme cases
        if best_valid_performance is None:
            best_valid_performance = [best_acc, 0.0, 0.0, 0.0, 0.0, 0.0]

        final_best_log = "\n" + "=" * 20 + " FINAL BEST METRICS SUMMARY " + "=" * 20
        final_best_log += f"\nBest Epoch: {best_epoch}"

        final_best_log += "\n\nBest Valid Performance:"
        final_best_log += "\n[ACC,\tBACC,\tSE,\t\tSP,\t\tMCC,\tAUC]\n"
        final_best_log += "{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f}".format(
            *best_valid_performance
        )

        final_best_log += "\n\nBest Valid Model Corresponding Test Performance:"
        final_best_log += "\n[ACC,\tBACC,\tSE,\t\tSP,\t\tMCC,\tAUC]\n"
        final_best_log += "{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f},\t{:.4f}".format(
            *best_test_performance
        )

        if token_stats is not None:
            final_best_log += "\n\nEntropy Patch Token Statistics on Test Set:"
            final_best_log += "\nFormat: avg_tokens | keep_ratio | reduction_ratio"
            final_best_log += (
                f"\nOriginal tokens: "
                f"{token_stats['avg_original_tokens']:.4f}"
            )
            final_best_log += (
                f"\nOriginal tokens + CLS: "
                f"{token_stats['avg_original_with_cls_tokens']:.4f}"
            )
            final_best_log += (
                f"\nPatch tokens: "
                f"{token_stats['avg_patch_tokens']:.4f}"
            )
            final_best_log += (
                f"\nGlobal tokens, CLS + patch: "
                f"{token_stats['avg_global_tokens']:.4f} | "
                f"{token_stats['keep_ratio']:.4f} | "
                f"{token_stats['reduction_ratio']:.4f}"
            )

        final_best_log += "\n" + "=" * 70

        print(final_best_log)
        to_log(final_best_log, params, start_time)

        # Optional: overwrite the checkpoint and save final test metrics and token statistics
        torch.save(
            {
                "state_dict": best_model_state,
                "best_acc": best_acc,
                "best_epoch": best_epoch,
                "best_valid_performance": best_valid_performance,
                "best_test_performance": best_test_performance,
                "token_stats": token_stats,
                "params": params,
            },
            save_path
        )

    else:
        warning = "\nWarning: best_model_state is None. No best model was saved."
        print(warning)
        to_log(warning, params, start_time)


# =========================================================
# 6. pipeline
# =========================================================
def evaluation_method(params):
    base_path = f"/data/{params['data_name']}"

    train_x, train_y = read_fasta(f"{base_path}/train_ref.fasta", params["seq_len"])
    valid_x, valid_y = read_fasta(f"{base_path}/valid_ref.fasta", params["seq_len"])
    test_x, test_y = read_fasta(f"{base_path}/test_ref.fasta", params["seq_len"])

    train_dataset = MyDataSet(list(train_x), list(train_y))
    valid_dataset = MyDataSet(list(valid_x), list(valid_y))
    test_dataset = MyDataSet(list(test_x), list(test_y))

    train_loader = DataLoader(
        train_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=params["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=params["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
    )

    train_model(
        train_loader,
        valid_loader,
        test_loader,
        params
    )


# =========================================================
# 7. main
# =========================================================
def main():
    params = {
        # optimization
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "batch_size": 64,
        "epoch": 50,
        "patience": 10,
        "seed": 0,

        # data
        "seq_len": 501,
        "data_name": "m1A",

        # Evo2 backbone
        "model_name": "evo2_7b",
        "layer_name": "blocks.28.mlp.l3",
        "freeze_evo2": True,

        # model structure
        "d_model": 256,
        "n_global_layers": 6,
        "n_heads": 8,
        "ff_dim": 512,
        "dropout": 0.1,
        "max_patches": 501,

        # entropy setting
        # =========================

        # full_vocab is more stable; acgt_only better reflects biological nucleotide distributions,
        # but depends on whether the tokenizer supports single-character encoding of A/C/G/T
        "entropy_mode": "acgt_only",

        # global, diff, hybrid
        "boundary_mode": "hybrid",

        # dynamic entropy splitting
        "dynamic_threshold": True,  #fixed thresholds: dynamic_threshold=False

        # Options: "mean_std" or "quantile" (dynamic mean-std method or dynamic quantile method)
        "dynamic_method": "mean_std",

        # Mean–standard deviation coefficients :
        # global_thr = mean(entropy) + global_alpha * std(entropy)
        # delta_thr  = mean(pos_diff) + delta_alpha * std(pos_diff)
        "global_alpha": 1.5,  # Smaller values produce lower thresholds and more segmentation boundaries
        "delta_alpha": 1.5,   # Controls sensitivity to abrupt entropy increases

        # Quantile levels
        # dynamic_method="quantile
        "global_quantile": 0.9,
        "delta_quantile": 0.9,

        # fallback fixed thresholds
        # dynamic_threshold=False
        # used only as fallback when dynamic_threshold=True.
        "global_threshold":1.1,
        "delta_threshold": 0.5,

        # patch size
        "min_patch_size": 2,
        "max_patch_size": 12,
    }

    set_seed(params["seed"])
    evaluation_method(params)


if __name__ == "__main__":
    main()