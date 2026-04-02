import csv
import statistics
from pathlib import Path

"""
   This file counts mean, median, std, max for number of guesses, time (in seconds), number of evaluations.

   It should be started only after all other algorithms were tested, so there are all files with data about games.
   In addition to console output, it now writes all summary rows to one CSV file.
"""

BASE_DIR = Path(__file__).resolve().parent
SUMMARY_CSV = BASE_DIR / "data_count_summary.csv"

DATASETS = [
    ("Rhodes_Random on 5000 games (ℓ=4, κ=6)", "rhodes_random_5000.csv"),
    ("Rhodes_Knuth on 5000 games (ℓ=4, κ=6)", "rhodes_knuth_5000.csv"),
    ("Rhodes_SA on 5000 games (ℓ=4, κ=6)", "rhodes_sa_5000.csv"),
    ("Rhodes_MERC on 5000 games (ℓ=4, κ=6)", "rhodes_merc_5000.csv"),
    ("Partynski_PSO on 5000 games (ℓ=4, κ=6)", "partynski_2014_results_5000.csv"),
    ("Cotta_Single on 5000 games (ℓ=4, κ=6)", "cotta_single_5000games_results.csv"),
    ("Cotta_Coop on 5000 games (ℓ=4, κ=6)", "cotta_coop_5000games_results.csv"),
    ("Cotta_Compete on 5000 games (ℓ=4, κ=6)", "cotta_compete_5000games_results.csv"),
    ("Merelo_Fast_Evo_Entropy on 5000 games (ℓ=4, κ=6)", "merelo_fastEvoEntropy_6x4_5000.csv"),
]

SUMMARY_FIELDS = [
    "algorithm",
    "source_file",
    "games",
    "guess_mean",
    "guess_median",
    "guess_std",
    "guess_max",
    "eval_mean",
    "eval_median",
    "eval_std",
    "eval_max",
    "time_mean",
    "time_median",
    "time_std",
    "time_max",
]


def s(lst):
    return {
        "mean": round(statistics.mean(lst), 4),
        "median": round(statistics.median(lst), 6),
        "std": round(statistics.stdev(lst), 4) if len(lst) > 1 else 0.0,
        "max": max(lst),
    }


def read_dataset(file_path):
    guesses_list = []
    evals_list = []
    times_list = []

    with open(file_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 5:
                continue

            try:
                guesses_list.append(int(row[2]))
                evals_list.append(int(row[3]))
                times_list.append(float(row[4]))
            except (TypeError, ValueError):
                continue

    if not guesses_list:
        raise ValueError(f"no numeric data rows found in {file_path.name}")

    return guesses_list, evals_list, times_list


def stats_row(prefix, values):
    stats = s(values)
    return {
        f"{prefix}_mean": stats["mean"],
        f"{prefix}_median": stats["median"],
        f"{prefix}_std": stats["std"],
        f"{prefix}_max": stats["max"],
    }


def process_dataset(label, source_file):
    file_path = BASE_DIR / source_file
    guesses_list, evals_list, times_list = read_dataset(file_path)

    g = s(guesses_list)
    e = s(evals_list)
    t = s(times_list)

    print(label)
    print(f"  Guesses  → mean={g['mean']}  median={g['median']}  std={g['std']}  max={g['max']}")
    print(f"  Evals    → mean={e['mean']}  median={e['median']}  std={e['std']}  max={e['max']}")
    print(f"  Time    → mean={t['mean']}  median={t['median']}  std={t['std']}  max={t['max']}")
    print()

    row = {
        "algorithm": label,
        "source_file": source_file,
        "games": len(guesses_list),
    }
    row.update(stats_row("guess", guesses_list))
    row.update(stats_row("eval", evals_list))
    row.update(stats_row("time", times_list))
    return row


def main():
    summary_rows = []

    for label, source_file in DATASETS:
        try:
            summary_rows.append(process_dataset(label, source_file))
        except FileNotFoundError:
            print(f"Skipping {label}: missing file {source_file}")
            print()
        except ValueError as exc:
            print(f"Skipping {label}: {exc}")
            print()

    if summary_rows:
        with open(SUMMARY_CSV, mode="w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary_rows)

        print(f"Summary CSV written to {SUMMARY_CSV}")