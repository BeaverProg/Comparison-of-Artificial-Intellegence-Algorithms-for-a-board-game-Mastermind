import time
from Mastermind_Simulator import MastermindSimulator
import random
import csv
import statistics
from collections import defaultdict
from typing import Tuple, List

# ====================== HELPER ======================
def hamming_neighbors(code: Tuple[int, ...], kappa: int) -> List[Tuple[int, ...]]:
    """Hamming distance-1 neighborhood (used by SA)."""
    n = len(code)
    neigh = []
    for i in range(n):
        for c_new in range(1, kappa + 1):
            if c_new != code[i]:
                new_c = list(code)
                new_c[i] = c_new
                neigh.append(tuple(new_c))
    return neigh

# ====================== ALGORITHMS (exact match to Rhodes) ======================

def play_random(sim: MastermindSimulator) -> Tuple[int, int]:
    """Uninformed random search (random initial + random consistent guess)."""
    evals = 0
    guesses = 0

    # First guess (random from full space)
    S = sim.get_consistent_set(0)
    q = random.choice(S)
    resp = sim.guess(q)
    guesses += 1

    while resp[0] != sim.ell:
        S = sim.get_consistent_set(0)
        q = random.choice(S)
        resp = sim.guess(q)
        guesses += 1
    return guesses, evals


def play_knuth(sim: MastermindSimulator) -> Tuple[int, int]:
    """Knuth's minimax (minimize maximum partition size), start 1122."""
    evals = 0
    guesses = 0
    q = (1, 1, 2, 2)
    resp = sim.guess(q)
    guesses += 1

    while resp[0] != sim.ell:
        S_list = sim.get_consistent_set(0)
        if len(S_list) <= 1:
            next_q = S_list[0] if S_list else None
        else:
            best_max = float('inf')
            best_q = None
            for q_cand in S_list:
                part = defaultdict(int)
                for m in S_list:
                    r = sim.response(q_cand, m)
                    evals += 1
                    part[r] += 1
                mmax = max(part.values()) if part else 0
                if mmax < best_max or (mmax == best_max and (best_q is None or q_cand < best_q)):
                    best_max = mmax
                    best_q = q_cand
            next_q = best_q
        resp = sim.guess(next_q)
        guesses += 1
    return guesses, evals


def play_sa(sim: MastermindSimulator, alpha: float = 2.0) -> Tuple[int, int]:
    """Simulated Annealing (α=2, Hamming-1 neighborhood, random initial)."""
    evals = 0
    guesses = 0

    # Initial random guess
    S = sim.get_consistent_set(0)
    ci = random.choice(S)
    resp = sim.guess(ci)
    guesses += 1

    while resp[0] != sim.ell:
        S_list = sim.get_consistent_set(0)
        S_set = set(S_list)
        neighbors = hamming_neighbors(ci, sim.kappa)
        S_prime = list(S_set | set(neighbors))

        # Sample until we accept a code
        while True:
            c = random.choice(S_prime)
            if c in S_set:
                next_q = c
                break
            else:
                # score vs ALL previous queries (including last)
                score_val = 0
                for prev_q, obs in sim.history:
                    comp = sim.response(prev_q, c)
                    evals += 1
                    score_val += abs(comp[0] - obs[0]) + abs(comp[1] - obs[1])
                p = alpha / (score_val + 1)
                if random.random() < p:
                    next_q = c
                    break
        resp = sim.guess(next_q)
        ci = next_q
        guesses += 1
    return guesses, evals


def play_merc(sim: MastermindSimulator) -> Tuple[int, int]:
    """MERC (max expected reduction = minimize ∑freq² / |S|), start 1122."""
    evals = 0
    guesses = 0
    q = (1, 1, 2, 2)
    resp = sim.guess(q)
    guesses += 1

    while resp[0] != sim.ell:
        S_list = sim.get_consistent_set(0)
        if len(S_list) <= 1:
            next_q = S_list[0] if S_list else None
        else:
            best_exp = float('inf')
            best_q = None
            n = len(S_list)
            for c in S_list:
                freq = defaultdict(int)
                for m in S_list:
                    r = sim.response(c, m)
                    evals += 1
                    freq[r] += 1
                sum_sq = sum(f * f for f in freq.values())
                exp_rem = sum_sq / n
                if exp_rem < best_exp or (exp_rem == best_exp and (best_q is None or c < best_q)):
                    best_exp = exp_rem
                    best_q = c
            next_q = best_q
        resp = sim.guess(next_q)
        guesses += 1
    return guesses, evals


# ====================== EXPERIMENT RUNNER ======================
def run_rhodes_experiments():
    sim = MastermindSimulator(colors=6, positions=4)
    sim.load_secrets("mastermind_5000_secrets.json")   # ← your fixed 5000 secrets

    algorithms = {
        "Random": play_random,
        "Knuth":  play_knuth,
        "SA":     play_sa,
        "MERC":   play_merc,
    }

    for name, func in algorithms.items():
        print(f"\n🚀 Running {name} on 5000 games (ℓ=4, κ=6)...")
        rows = []
        guesses_list = []
        evals_list = []
        times_list = []

        for gid in range(5000):
            print(gid)
            sim.new_game(gid)
            start = time.perf_counter()
            g, e = func(sim)
            t = time.perf_counter() - start

            rows.append([gid, str(sim.secret), g, e, round(t, 6), name, "6,4"])
            guesses_list.append(g)
            evals_list.append(e)
            times_list.append(t)

        # CSV
        with open(f"rhodes_{name.lower()}_5000.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["game_id", "secret", "guesses", "evaluations", "time_seconds", "algorithm", "size"])
            w.writerows(rows)

        # Stats (exactly Table III format)
        def s(lst):
            return {
                "mean": round(statistics.mean(lst), 4 if name != "Random" else 1),
                "median": statistics.median(lst),
                "std": round(statistics.stdev(lst), 4 if name != "Random" else 1),
                "max": max(lst)
            }

        g = s(guesses_list)
        e = s(evals_list)
        t_mean = round(statistics.mean(times_list), 4)

        print(f"  Guesses  → mean={g['mean']}  median={g['median']}  std={g['std']}  max={g['max']}")
        print(f"  Evals    → mean={e['mean']}  median={e['median']}  std={e['std']}")
        print(f"  Time     → mean={t_mean} s/game")
        print(f"  → CSV saved: rhodes_{name.lower()}_5000.csv")

    print("\n✅ All Rhodes algorithms finished. CSVs ready for your research comparison!")


if __name__ == "__main__":
    random.seed(42)          # reproducible SA runs
    run_rhodes_experiments()