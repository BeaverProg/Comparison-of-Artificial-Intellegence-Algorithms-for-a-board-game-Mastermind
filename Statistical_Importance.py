import csv
import math
import statistics
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SUMMARY_CSV = BASE_DIR / "data_count_summary.csv"
SIGNIFICANCE_CSV = BASE_DIR / "statistical_significance_mm64.csv"

DATASETS = [
    ("Random (Rhodes 2019)", "rhodes_random_5000.csv"),
    ("Knuth (Rhodes 2019)", "rhodes_knuth_5000.csv"),
    ("SA (Rhodes 2019)", "rhodes_sa_5000.csv"),
    ("MERC (Rhodes 2019)", "rhodes_merc_5000.csv"),
    ("Partynski_PSO (Partynski 2014)", "partynski_2014_results_5000.csv"),
    ("Cotta_Single", "cotta_single_5000games_results.csv"),
    ("Cotta_Coop", "cotta_coop_5000games_results.csv"),
    ("Cotta_Compete", "cotta_compete_5000games_results.csv"),
    ("Merelo_Fast_Evo_Entropy", "merelo_fastEvoEntropy_6x4_5000.csv"),
]

SOURCE_TO_LABEL = {source_file: label for label, source_file in DATASETS}


def _betacf(a, b, x):
    max_iter = 200
    eps = 3e-7
    fpmin = 1e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_h = d * c
        h *= del_h

        if abs(del_h - 1.0) < eps:
            break

    return h


def _regularized_incomplete_beta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t_value, df):
    if df <= 0:
        return float("nan")
    if math.isinf(t_value):
        return 1.0 if t_value > 0 else 0.0
    if t_value == 0:
        return 0.5

    x = df / (df + t_value * t_value)
    ibeta = _regularized_incomplete_beta(df / 2.0, 0.5, x)
    if t_value > 0:
        return 1.0 - 0.5 * ibeta
    return 0.5 * ibeta


def welch_ttest(a1, a2):
    """Welch's t-test using only mean, std, and n."""
    mean1, std1, n1 = a1["mean"], a1["std"], a1["n"]
    mean2, std2, n2 = a2["mean"], a2["std"], a2["n"]

    se_sq = (std1 * std1) / n1 + (std2 * std2) / n2
    if se_sq == 0:
        if mean1 == mean2:
            return 0.0, "1.00e+00"
        return math.copysign(float("inf"), mean1 - mean2), "0.00e+00"

    t_value = (mean1 - mean2) / math.sqrt(se_sq)

    numerator = se_sq * se_sq
    denominator = 0.0
    if std1 > 0:
        denominator += ((std1 * std1) / n1) ** 2 / (n1 - 1) if n1 > 1 else 0.0
    if std2 > 0:
        denominator += ((std2 * std2) / n2) ** 2 / (n2 - 1) if n2 > 1 else 0.0

    if denominator == 0:
        df = float("inf")
    else:
        df = numerator / denominator

    if math.isinf(df):
        # Normal approximation for very large degrees of freedom.
        tail = 1.0 - 0.5 * (1.0 + math.erf(abs(t_value) / math.sqrt(2.0)))
    else:
        tail = 1.0 - _student_t_cdf(abs(t_value), df)

    p_value = max(0.0, min(1.0, 2.0 * tail))
    return round(t_value, 3), f"{p_value:.2e}"


def read_guess_stats_from_raw(file_path):
    values = []

    with open(file_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        for row in reader:
            if len(row) < 5:
                continue

            try:
                values.append(float(row[2]))
            except (TypeError, ValueError):
                continue

    if not values:
        raise ValueError(f"no numeric guess data found in {file_path.name}")

    return {
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def read_algorithms_from_summary():
    algorithms = {}

    with open(SUMMARY_CSV, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            source_file = (row.get("source_file") or "").strip()
            label = SOURCE_TO_LABEL.get(source_file)
            if not label:
                continue

            try:
                algorithms[label] = {
                    "mean": float(row["guess_mean"]),
                    "std": float(row["guess_std"]),
                    "n": int(float(row["games"])),
                }
            except (KeyError, TypeError, ValueError):
                continue

    return algorithms


def load_algorithms():
    if SUMMARY_CSV.exists():
        algorithms = read_algorithms_from_summary()
        if algorithms:
            return algorithms

    algorithms = {}
    for label, source_file in DATASETS:
        file_path = BASE_DIR / source_file
        if not file_path.exists():
            continue
        try:
            algorithms[label] = read_guess_stats_from_raw(file_path)
        except ValueError:
            continue

    if not algorithms:
        raise FileNotFoundError(
            "No usable summary CSV or raw experiment CSV files were found. "
            "Run Data_Count.py first, or make sure the raw experiment outputs exist."
        )

    return algorithms


def write_significance_csv(rows, headers, path):
    with open(path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


algorithms = load_algorithms()

# Compute ALL pairwise comparisons
results = []
for alg1, alg2 in combinations(algorithms.keys(), 2):
    t, p_str = welch_ttest(algorithms[alg1], algorithms[alg2])
    p = float(p_str)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    results.append(
        {
            "Algorithm 1": alg1,
            "Algorithm 2": alg2,
            "Alg1 Mean": algorithms[alg1]["mean"],
            "Alg1 Std": algorithms[alg1]["std"],
            "Alg1 N": algorithms[alg1]["n"],
            "Alg2 Mean": algorithms[alg2]["mean"],
            "Alg2 Std": algorithms[alg2]["std"],
            "Alg2 N": algorithms[alg2]["n"],
            "t-stat": t,
            "p-value": p_str,
            "Significance": sig,
        }
    )

headers = [
    "Algorithm 1",
    "Algorithm 2",
    "Alg1 Mean",
    "Alg1 Std",
    "Alg1 N",
    "Alg2 Mean",
    "Alg2 Std",
    "Alg2 N",
    "t-stat",
    "p-value",
    "Significance",
]

write_significance_csv(results, headers, SIGNIFICANCE_CSV)
print(f"Saved {len(results)} pairwise comparisons to {SIGNIFICANCE_CSV}")
