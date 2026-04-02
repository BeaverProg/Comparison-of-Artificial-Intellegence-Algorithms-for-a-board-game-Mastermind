from Mastermind_Simulator import MastermindSimulator
import random
import time
import csv
import statistics
from typing import List, Tuple


class PartynskiAlgorithm:
    def __init__(self, sim: MastermindSimulator):
        self.sim = sim
        self.k = 5                  # clusters
        self.l = 8                  # agents per cluster
        self.dist_min = 1
        self.dist_max = 2           # per user recommendation + paper judgment for (6,4)
        self.dist_pull = 1
        self.evals_per_game = 0     # fitness calls (evaluations)

    def _random_code(self) -> List[int]:
        """Random code respecting valid[][] pruning."""
        code = []
        for i in range(self.sim.ell):
            poss = [c for c in range(1, self.sim.kappa + 1) if self.sim.valid[i][c]]
            code.append(random.choice(poss))
        return code

    def fitness(self, g: List[int]) -> int:
        """f(g) = Σ d(h(g, g_i), r_i) — exactly as in Partyński (2014)."""
        self.evals_per_game += 1
        total = 0
        for prev_guess, (obs_b, obs_w) in self.sim.history:
            # h(secret=g, guess=prev_guess) = response(prev_guess, g)
            h_b, h_w = self.sim.response(tuple(prev_guess), tuple(g))
            total += abs(h_b - obs_b) + abs(h_w - obs_w)
        return total

    def _disperse(self, agent: List[int]) -> List[int]:
        """Disperse function (respect valid[][])."""
        new = agent[:]
        dist = random.randint(self.dist_min, self.dist_max)
        for _ in range(dist):
            if random.random() < 0.5:
                # random swap
                i = random.randint(0, self.sim.ell - 1)
                j = random.randint(0, self.sim.ell - 1)
                while j == i:
                    j = random.randint(0, self.sim.ell - 1)
                new[i], new[j] = new[j], new[i]
            else:
                # change one digit
                pos = random.randint(0, self.sim.ell - 1)
                poss = [c for c in range(1, self.sim.kappa + 1)
                        if self.sim.valid[pos][c] and c != new[pos]]
                if poss:
                    new[pos] = random.choice(poss)
        return new

    def _pull(self, target: List[int], best: List[int]):
        """Pull function."""
        for _ in range(self.dist_pull):
            k = random.randint(0, self.sim.ell - 1)
            target[k] = best[k]

    # ====================== LOCAL FUNCTIONS ======================
    def _local1(self, g: List[int]) -> List[int]:
        """Local function (1): greedy replacement per position (strict improvement)."""
        current = g[:]
        for pos in range(self.sim.ell):
            curr_f = self.fitness(current)
            best_f = curr_f
            best_c = current[pos]
            poss = [c for c in range(1, self.sim.kappa + 1)
                    if self.sim.valid[pos][c] and c != current[pos]]
            for c in poss:
                temp = current[:]
                temp[pos] = c
                f_temp = self.fitness(temp)
                if f_temp < best_f:
                    best_f = f_temp
                    best_c = c
            if best_f < curr_f:
                current[pos] = best_c
        return current

    def _local2(self, g: List[int]) -> List[int]:
        """Local function (2): sequential pairwise swaps (accept <=)."""
        current = g[:]
        for i in range(self.sim.ell):
            for j in range(i + 1, self.sim.ell):
                if current[i] == current[j]:
                    continue
                old_f = self.fitness(current)
                current[i], current[j] = current[j], current[i]
                new_f = self.fitness(current)
                if new_f > old_f:  # revert if worse
                    current[i], current[j] = current[j], current[i]
                # else keep (even if equal)
        return current

    def _local3(self, g: List[int]) -> List[int]:
        """Local function (3): sequential triplet cyclic swaps (accept <=, choose best)."""
        current = g[:]
        for i in range(self.sim.ell):
            for j in range(i + 1, self.sim.ell):
                for k in range(j + 1, self.sim.ell):
                    old_f = self.fitness(current)
                    # Swap 1: d_k d_i d_j
                    t1 = current[:]
                    t1[i], t1[j], t1[k] = current[k], current[i], current[j]
                    f1 = self.fitness(t1)
                    # Swap 2: d_j d_k d_i
                    t2 = current[:]
                    t2[i], t2[j], t2[k] = current[j], current[k], current[i]
                    f2 = self.fitness(t2)

                    candidates = []
                    if f1 <= old_f:
                        candidates.append((f1, t1))
                    if f2 <= old_f:
                        candidates.append((f2, t2))

                    if candidates:
                        # choose largest reduction (smallest f)
                        candidates.sort(key=lambda x: x[0])
                        current = candidates[0][1]
        return current

    def _local_search(self, g: List[int]) -> List[int]:
        """Full local search loop (exactly matches Partyński pseudocode)."""
        current = g[:]
        current_f = self.fitness(current)
        while True:
            # Local 1
            g1 = self._local1(current)
            f1 = self.fitness(g1)
            if f1 < current_f:
                current = g1
                current_f = f1
                continue
            # Local 2
            g2 = self._local2(g1)
            f2 = self.fitness(g2)
            if f2 < current_f:
                current = g2
                current_f = f2
                continue
            # Local 3
            g3 = self._local3(g2)
            f3 = self.fitness(g3)
            if f3 < current_f:
                current = g3
                current_f = f3
                continue
            # local minimum reached
            break
        return current

    # ====================== MAIN SEARCH ======================
    def find_consistent_guess(self) -> Tuple[int, ...]:
        """Returns a consistent guess (fitness == 0). Matches paper exactly."""
        if not self.sim.history:
            return tuple(self._random_code())

        # Endgame special handling (paper Section III.C)
        if self.sim.endgame and self.sim.history:
            last = list(self.sim.history[-1][0])
            # Try local 2 + 3 on most recent guess
            improved = self._local2(last)
            if self.fitness(improved) == 0:
                return tuple(improved)
            improved = self._local3(improved)
            if self.fitness(improved) == 0:
                return tuple(improved)
            # else fall through to full search

        # === Full cluster search ===
        clusters: List[List[List[int]]] = []
        for _ in range(self.k):
            head = self._random_code()
            cl = [head]
            for __ in range(self.l - 1):
                cl.append(self._disperse(head))
            clusters.append(cl)

        global_best: List[int] = []
        global_f = float('inf')

        while True:
            # Local search phase
            for cl in clusters:
                for idx in range(len(cl)):
                    new_agent = self._local_search(cl[idx])
                    f_new = self.fitness(new_agent)
                    cl[idx] = new_agent
                    if f_new == 0:
                        return tuple(new_agent)
                    if f_new < global_f:
                        global_f = f_new
                        global_best = new_agent[:]

            # Per-cluster disperse + random head
            for cl in clusters:
                # best in this cluster
                best_idx = min(range(len(cl)), key=lambda j: self.fitness(cl[j]))
                best_cl = cl[best_idx][:]
                for j in range(len(cl)):
                    cl[j] = self._disperse(best_cl)
                # set head to random (diversity)
                cl[0] = self._random_code()

            # Global pull
            if global_best is None:
                global_best = clusters[0][0][:]
            for cl in clusters:
                for agent in cl:
                    self._pull(agent, global_best)


# ====================== EXPERIMENT RUNNER (exactly 5000 games) ======================
if __name__ == "__main__":
    # One-time setup (same secrets for ALL algorithms)
    sim = MastermindSimulator(colors=6, positions=4)
    sim.save_secrets("mastermind_5000_secrets.json")  # optional, already done

    algo = PartynskiAlgorithm(sim)

    csv_rows = [["game_id", "secret", "guesses", "evaluations", "time_seconds", "algorithm", "size"]]
    guesses_list = []
    evals_list = []
    times_list = []

    print("Running Partynski (2014) on 5000 games (κ=6, ℓ=4) ...")
    for gid in range(5000):
        start = time.perf_counter()
        sim.new_game(gid)
        algo.evals_per_game = 0

        guesses_count = 0
        while True:
            guess_code = algo.find_consistent_guess()
            resp = sim.guess(guess_code)
            guesses_count += 1
            if resp[0] == sim.ell:
                break

        duration = time.perf_counter() - start
        secret_str = str(sim.secret)

        csv_rows.append([gid, secret_str, guesses_count, algo.evals_per_game, round(duration, 6),
                         "Partynski2014", "(6,4)"])

        guesses_list.append(guesses_count)
        evals_list.append(algo.evals_per_game)
        times_list.append(duration)

    # Save raw CSV
    with open("partynski_2014_results_5000.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)

    # Statistics (exactly what Partyński reports + user checklist)
    print("\n=== PARTYŃSKI (2014) RESULTS (5000 games, κ=6, ℓ=4) ===")
    print(f"Guesses:   mean={statistics.mean(guesses_list):.3f}  "
          f"median={statistics.median(guesses_list):.1f}  "
          f"std={statistics.stdev(guesses_list):.3f}  "
          f"max={max(guesses_list)}")
    print(f"Evaluations: mean={statistics.mean(evals_list):.0f}  "
          f"median={statistics.median(evals_list):.0f}  "
          f"std={statistics.stdev(evals_list):.0f}")
    print(f"Time (s/game): mean={statistics.mean(times_list):.4f}  "
          f"std={statistics.stdev(times_list):.4f}")
    print(f"CSV saved: partyński_2014_results_5000.csv")
    print(f"Ready for comparison with Knuth, SA, MERC, Berghman, Merelo, etc.")