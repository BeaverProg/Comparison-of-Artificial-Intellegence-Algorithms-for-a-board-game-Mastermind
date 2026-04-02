import random
import time
import math
import csv
from collections import defaultdict
from typing import Tuple, List
from Mastermind_Simulator import MastermindSimulator


class FastEvoEntropy:
    def __init__(self, sim: MastermindSimulator,
                 pop_size: int = 100,
                 tournament_size: int = 8,
                 consistent_limit: int = 10):
        self.sim = sim
        self.pop_size = pop_size
        self.tourn = tournament_size
        self.cons_limit = consistent_limit
        self.cross_rate = 0.80
        self.mut_rate = 0.10
        self.perm_rate = 0.10
        self.repl_rate = 0.75
        self.max_gens = 50                     # safety cap (paper uses ~50)
        self.endgame_gens = 5                  # extra effort in endgame

    # ====================== ENTROPY SCORE ======================
    def _entropy(self, candidate: Tuple[int, ...], consistent_set: List[Tuple[int, ...]]) -> float:
        if not consistent_set:
            return 0.0
        partitions = defaultdict(int)
        for other in consistent_set:
            b, w = self.sim.response(candidate, other)
            partitions[(b, w)] += 1
        total = len(consistent_set)
        ent = 0.0
        for cnt in partitions.values():
            p = cnt / total
            if p > 0:
                ent -= p * math.log2(p)
        return ent

    # ====================== FITNESS ======================
    def _fitness(self, candidate: Tuple[int, ...], history: List, collected_consistent: List) -> float:
        if not self.sim.is_consistent(candidate, history):
            # Manhattan distance to consistency (paper formula)
            dist = 0
            for g, (b_obs, w_obs) in history:
                b, w = self.sim.response(candidate, g)
                dist += abs(b - b_obs) + abs(w - w_obs)
            max_dist = 2 * len(history) * self.sim.ell
            return 1.0 - (dist / max_dist) if max_dist > 0 else 0.0

        # Consistent → 1.0 + entropy bonus using CURRENT collected set
        return 1.0 + self._entropy(candidate, collected_consistent)

    # ====================== OPERATORS ======================
    def _crossover(self, p1: List[int], p2: List[int]) -> List[int]:
        if random.random() > self.cross_rate:
            return p1[:]
        pt = random.randint(1, self.sim.ell - 1)
        return p1[:pt] + p2[pt:]

    def _mutate(self, ind: List[int]) -> List[int]:
        if random.random() > self.mut_rate:
            return ind
        pos = random.randint(0, self.sim.ell - 1)
        possible = [c for c in range(1, self.sim.kappa + 1) if self.sim.valid[pos][c]]
        if possible:
            ind[pos] = random.choice(possible)
        return ind

    def _shift_or_swap(self, ind: List[int]) -> List[int]:
        if random.random() > self.perm_rate:
            return ind
        if random.random() < 0.5:  # Shift (paper FastEvoEntropy)
            shift = random.choice([-1, 1])
            ind = ind[shift:] + ind[:shift]
        else:  # Swap two different positions
            i, j = random.sample(range(self.sim.ell), 2)
            ind[i], ind[j] = ind[j], ind[i]
        return ind

    # ====================== EA CORE ======================
    def _run_ea(self) -> Tuple[Tuple[int, ...], int]:
        """Returns best guess + number of fitness evaluations this turn"""
        evals = 0
        history = self.sim.history
        collected = []                    # consistent solutions found this turn

        # Seeded initialization (paper)
        prev_cons = self.sim.get_consistent_set(max_size=self.cons_limit * 2)
        if not prev_cons:
            prev_cons = list(self.sim._generate_candidates())
        pop = [random.choice(prev_cons) for _ in range(self.pop_size)]

        # Convert to mutable lists for operators
        pop = [list(ind) for ind in pop]

        best_guess = None
        best_score = -1.0
        gens = 0

        while len(collected) < self.cons_limit and gens < self.max_gens:
            gens += 1
            new_pop = []

            # Tournament selection + operators
            for _ in range(self.pop_size):
                # Tournament
                tournament = random.sample(pop, self.tourn)
                parent = max(tournament, key=lambda ind: self._fitness(tuple(ind), history, collected))
                child = self._crossover(parent, random.choice(pop))
                child = self._mutate(child)
                child = self._shift_or_swap(child)

                c_tuple = tuple(child)
                evals += 1
                fit = self._fitness(c_tuple, history, collected)

                if self.sim.is_consistent(c_tuple, history):
                    if c_tuple not in collected:
                        collected.append(c_tuple)
                    if fit > best_score:
                        best_score = fit
                        best_guess = c_tuple

                new_pop.append(child)

            # Elitist replacement (paper replacement rate)
            pop = new_pop[:int(self.repl_rate * self.pop_size)] + pop[:int((1 - self.repl_rate) * self.pop_size)]

            # Early stop in endgame
            if self.sim.endgame and len(collected) >= 2:
                break

        # Final selection among collected consistent (entropy)
        if collected:
            best_guess = max(collected, key=lambda c: self._entropy(c, collected))
        else:
            # fallback (very rare)
            best_guess = tuple(random.choice(list(self.sim._generate_candidates())))

        return best_guess, evals

    # ====================== ONE FULL GAME ======================
    def play_one_game(self) -> Tuple[int, int, float]:
        start = time.time()
        total_evals = 0
        guesses = 0

        self.sim.new_game()
        secret = self.sim.secret

        while True:
            guesses += 1
            if guesses == 1:
                guess = (1, 1, 2, 2)          # matches every baseline paper
            else:
                guess, evals_this = self._run_ea()
                total_evals += evals_this

            resp = self.sim.guess(guess)
            if resp[0] == self.sim.ell:
                break

        duration = time.time() - start
        return guesses, total_evals, round(duration, 6)


# ====================== EXPERIMENT RUNNER ======================
def run_merelo_experiment(num_games: int = 5000, colors: int = 6, positions: int = 4):
    sim = MastermindSimulator(colors=colors, positions=positions)
    sim.load_secrets("mastermind_5000_secrets.json")

    algo = FastEvoEntropy(sim)

    results = []
    guesses_list = []
    evals_list = []

    print(f"Running FastEvoEntropy (Merelo 2013) — {num_games} games on ({colors},{positions})")
    for i in range(num_games):
        print(i)
        g, e, t = algo.play_one_game()
        results.append((i, list(sim.secret), g, e, t))
        guesses_list.append(g)
        evals_list.append(e)

        if (i + 1) % 500 == 0:
            print(f"  {i+1:4d}/{num_games}  guesses={g}  evals={e}")

    # Statistics (exactly what the paper reports)
    mean_g = sum(guesses_list) / num_games
    median_g = sorted(guesses_list)[num_games // 2]
    std_g = (sum((x - mean_g) ** 2 for x in guesses_list) / num_games) ** 0.5
    max_g = max(guesses_list)

    mean_e = sum(evals_list) / num_games
    median_e = sorted(evals_list)[num_games // 2]
    std_e = (sum((x - mean_e) ** 2 for x in evals_list) / num_games) ** 0.5

    print("\n=== FASTEVOENTROPY RESULTS ===")
    print(f"Guesses : mean={mean_g:.3f}  median={median_g}  std={std_g:.3f}  max={max_g}")
    print(f"Evaluations: mean={mean_e:.1f}  median={median_e}  std={std_e:.1f}")

    # Save CSV for your research
    with open(f"merelo_fastEvoEntropy_{colors}x{positions}_5000.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game_id", "secret", "guesses", "evaluations", "time_sec", "algorithm", "size"])
        for row in results:
            writer.writerow([row[0], row[1], row[2], row[3], row[4], "FastEvoEntropy", f"{colors}x{positions}"])

    return mean_g, mean_e


if __name__ == "__main__":
    # One-time setup (run once)
    # sim = MastermindSimulator(6,4)
    # sim.save_secrets()

    run_merelo_experiment(5000, colors=6, positions=4)