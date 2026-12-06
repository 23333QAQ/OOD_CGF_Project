"""Zero-dependency offline verification of CGF V3 (single-view kNN) on saved 3-seed samples.

Calibrates strictly on ID_Validation in each seed's saved generalization samples CSV
and evaluates on ID_Test vs OOD_CIFAR100, OOD_SVHN, OOD_DTD.
Exports summary CSV to outputs/06_v3_offline/v3_offline_mean_std_percent.csv.
"""
import bisect
import csv
import math
import statistics
from pathlib import Path

SEEDS = [42, 43, 44]
OOD_DATASETS = ["OOD_CIFAR100", "OOD_SVHN", "OOD_DTD"]


def ecdf_midrank(values, sorted_ref, laplace=True):
    n = len(sorted_ref)
    out = []
    for v in values:
        l = bisect.bisect_left(sorted_ref, v)
        r = bisect.bisect_right(sorted_ref, v)
        if laplace:
            out.append((l + r + 1.0) / (2.0 * (n + 1.0)))
        else:
            out.append((l + r) / (2.0 * n))
    return out


def fit_zscore(values):
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    std = math.sqrt(var) if var > 1e-16 else 1.0
    return mean, std


def apply_zscore(values, cal):
    mean, std = cal
    return [(x - mean) / std for x in values]


def compute_ood_metrics(id_scores, ood_scores):
    n1, n0 = len(id_scores), len(ood_scores)
    pairs = [(s, 1) for s in id_scores] + [(s, 0) for s in ood_scores]
    pairs.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    total = n1 + n0
    while i < total:
        j = i
        while j < total and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum += pos * avg_rank
        i = j
    auroc = (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    s_id = sorted(id_scores)
    idx = 0.05 * (n1 - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    thr = s_id[lo] + (idx - lo) * (s_id[hi] - s_id[lo])
    fpr95 = sum(1 for x in ood_scores if x >= thr) / n0
    return auroc * 100.0, fpr95 * 100.0


def main():
    root = Path(__file__).resolve().parent
    sample_dir = root / "outputs" / "04_generalization"
    out_dir = root / "outputs" / "06_v3_offline"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_method = {}
    for seed in SEEDS:
        path = sample_dir / f"cgf_generalization_seed{seed}_samples.csv"
        data = {}
        with path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                ds = row["dataset"]
                if ds not in data:
                    data[ds] = {k: [] for k in ("Energy", "Energy_TTA", "kNN", "Consistency")}
                for k in data[ds]:
                    data[ds][k].append(float(row[k]))

        val = data["ID_Validation"]
        refs = {k: sorted(val[k]) for k in val}
        zcals = {k: fit_zscore(val[k]) for k in val}

        scored = {}
        for ds, d in data.items():
            if ds == "ID_Validation":
                continue
            z_e = apply_zscore(d["Energy"], zcals["Energy"])
            z_et = apply_zscore(d["Energy_TTA"], zcals["Energy_TTA"])
            z_k = apply_zscore(d["kNN"], zcals["kNN"])

            r_c = ecdf_midrank(d["Consistency"], refs["Consistency"], laplace=False)
            r_c_s = ecdf_midrank(d["Consistency"], refs["Consistency"], laplace=True)
            log_et = [math.log(u) for u in ecdf_midrank(d["Energy_TTA"], refs["Energy_TTA"], laplace=True)]
            log_k = [math.log(u) for u in ecdf_midrank(d["kNN"], refs["kNN"], laplace=True)]

            scored[ds] = {
                "Energy": d["Energy"],
                "kNN": d["kNN"],
                "CGF_V1": [c * e + (1.0 - c) * k for e, k, c in zip(z_e, z_k, d["Consistency"])],
                "CGF_V2": [0.5 * r * e + (1.0 - 0.5 * r) * k for e, k, r in zip(z_e, z_k, r_c)],
                "FixedRankMatched": [0.25 * e + 0.75 * k for e, k in zip(z_e, z_k)],
                "FixedRankTTA": [0.25 * e + 0.75 * k for e, k in zip(z_et, z_k)],
                "CGF_V3_Fisher_Equal_1vK": [k + e for e, k in zip(log_et, log_k)],
                "CGF_V3_Fisher_1vK": [k + 0.5 * e for e, k in zip(log_et, log_k)],
                "CGF_V3_InconsistencyGate_1vK": [
                    k + 0.5 * (1.0 - r) * e for e, k, r in zip(log_et, log_k, r_c_s)
                ],
            }

        for m in scored["ID_Test"]:
            per_method.setdefault(m, {o: [] for o in OOD_DATASETS})
            for o in OOD_DATASETS:
                per_method[m][o].append(compute_ood_metrics(scored["ID_Test"][m], scored[o][m]))

    rows = []
    header = f"{'Method':30s} | {'CIFAR-100':15s} | {'SVHN':15s} | {'DTD':15s} | {'Macro (AUC/FPR)':17s}"
    print(header)
    print("-" * len(header))
    for m, d in per_method.items():
        cols = []
        macro_auc_seeds = [0.0] * len(SEEDS)
        macro_fpr_seeds = [0.0] * len(SEEDS)
        for o in OOD_DATASETS:
            aucs = [x[0] for x in d[o]]
            fprs = [x[1] for x in d[o]]
            for idx in range(len(SEEDS)):
                macro_auc_seeds[idx] += aucs[idx] / len(OOD_DATASETS)
                macro_fpr_seeds[idx] += fprs[idx] / len(OOD_DATASETS)
            rows.append({
                "OOD_dataset": o,
                "method": m,
                "AUROC_mean": round(statistics.mean(aucs), 4),
                "AUROC_std": round(statistics.stdev(aucs), 4),
                "FPR95_mean": round(statistics.mean(fprs), 4),
                "FPR95_std": round(statistics.stdev(fprs), 4),
            })
            cols.append(f"{statistics.mean(aucs):5.2f} / {statistics.mean(fprs):5.2f}")

        m_auc = statistics.mean(macro_auc_seeds)
        m_fpr = statistics.mean(macro_fpr_seeds)
        rows.append({
            "OOD_dataset": "MACRO",
            "method": m,
            "AUROC_mean": round(m_auc, 4),
            "AUROC_std": round(statistics.stdev(macro_auc_seeds), 4),
            "FPR95_mean": round(m_fpr, 4),
            "FPR95_std": round(statistics.stdev(macro_fpr_seeds), 4),
        })
        print(f"{m:30s} | {cols[0]:15s} | {cols[1]:15s} | {cols[2]:15s} | {m_auc:5.2f} / {m_fpr:5.2f}")

    out_csv = out_dir / "v3_offline_mean_std_percent.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["OOD_dataset", "method", "AUROC_mean", "AUROC_std", "FPR95_mean", "FPR95_std"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved offline V3 verification table to {out_csv}")


if __name__ == "__main__":
    main()
