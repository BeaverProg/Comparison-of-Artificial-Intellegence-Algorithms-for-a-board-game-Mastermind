from Mastermind_Simulator import MastermindSimulator
import random
import time
import csv
import math
from typing import Tuple, List
import statistics as stats


class CottaPlayer:

    def __init__(self, sim: MastermindSimulator, variant: str = "single"):
        self.sim = sim
        self.variant = variant  # "single", "coop", or "compete"
        self.previous_feasible: List[Tuple[int, ...]] = []
        self.kappa = sim.kappa
        self.ell = sim.ell
        self.pop_size = 100 if variant == "single" else 50
        self.max_gens = 50
        self.target_feasible = 10
        self.tournament_size = 3
        self.crossover_prob = 0.8
        self.mutation_prob = 0.1
        self.permute_prob = 0.1

    def reset(self):
        """Reset per-game state (must be called before each new game)."""
        self.previous_feasible = []

    def _random_code(self) -> Tuple[int, ...]:
        return tuple(random.randint(1, self.kappa) for _ in range(self.ell))

    def _fitness(self, ind: Tuple[int, ...], feasible_set: List[Tuple[int, ...]]) -> float:
        """Manhattan for infeasible + 1.0 + entropy for feasible."""
        # Consistency checks = responses to history
        is_cons = self.sim.is_consistent(ind)
        if not is_cons:
            dist = 0
            for g, obs in self.sim.history:
                calc = self.sim.response(ind, g)
                dist += abs(calc[0] - obs[0]) + abs(calc[1] - obs[1])
            max_d = 2 * self.ell * max(len(self.sim.history), 1)
            return 1.0 - (dist / max_d)

        # Feasible → entropy bonus
        if len(feasible_set) < 2:
            return 1.0
        partition = {}
        for other in feasible_set:
            b, w = self.sim.response(ind, other)
            key = (b, w)
            partition[key] = partition.get(key, 0) + 1
        ent = 0.0
        total = len(feasible_set)
        for cnt in partition.values():
            if cnt > 0:
                p = cnt / total
                ent -= p * math.log2(p)
        return 1.0 + ent

    def _evolve_one_pop(self, pop_size: int, prev_feas: List[Tuple[int, ...]]) -> Tuple[List[Tuple[int, ...]], int]:
        """Evolve one population. Returns final population + eval count for this pop."""
        evals = 0
        # Seeded initialization
        if prev_feas:
            pop = random.choices(prev_feas, k=pop_size)
        else:
            pop = [self._random_code() for _ in range(pop_size)]

        for gen in range(self.max_gens):
            # Compute fitness (this is where evals happen)
            fit_list = []
            feas_in_pop = []
            for ind in pop:
                f = self._fitness(ind, feas_in_pop)  # note: we use only feas found so far in this pop
                fit_list.append(f)
                if f >= 1.0:  # feasible
                    feas_in_pop.append(ind)
                evals += len(self.sim.history) + (len(feas_in_pop) if f >= 1.0 else 0)

            if len(feas_in_pop) >= self.target_feasible:
                break

            # Tournament selection + operators
            new_pop = []
            for _ in range(pop_size):
                # Select two parents
                p1 = max(random.sample(pop, self.tournament_size), key=lambda x: fit_list[pop.index(x)])
                p2 = max(random.sample(pop, self.tournament_size), key=lambda x: fit_list[pop.index(x)])
                # Crossover
                if random.random() < self.crossover_prob:
                    pt = random.randint(1, self.ell - 1)
                    child = list(p1[:pt] + p2[pt:])
                else:
                    child = list(p1)
                # Mutation
                if random.random() < self.mutation_prob:
                    pos = random.randint(0, self.ell - 1)
                    child[pos] = random.randint(1, self.kappa)
                # Permutation
                if random.random() < self.permute_prob:
                    i, j = random.sample(range(self.ell), 2)
                    child[i], child[j] = child[j], child[i]
                new_pop.append(tuple(child))

            # Elitism: keep best
            best_idx = max(range(len(pop)), key=lambda i: fit_list[i])
            new_pop[0] = pop[best_idx]  # replace worst with best
            pop = new_pop

        return pop, evals

    def get_next_guess(self) -> Tuple[Tuple[int, ...], int]:
        """Return best guess + total evaluations for this move."""
        self.evals_this = 0

        if self.variant == "single":
            pop, ev = self._evolve_one_pop(self.pop_size, self.previous_feasible)
            self.evals_this += ev
            final_feas = [ind for ind in pop if self.sim.is_consistent(ind)]
        else:
            # Two subpopulations
            pop1, ev1 = self._evolve_one_pop(self.pop_size, self.previous_feasible)
            pop2, ev2 = self._evolve_one_pop(self.pop_size, self.previous_feasible)
            self.evals_this += ev1 + ev2

            if self.variant == "coop":
                # Cooperating: exchange best feasible each generation (simulated here at end)
                feas1 = [ind for ind in pop1 if self.sim.is_consistent(ind)]
                feas2 = [ind for ind in pop2 if self.sim.is_consistent(ind)]
                if feas1 and feas2:
                    best1 = max(feas1, key=lambda x: self._fitness(x, feas1))
                    best2 = max(feas2, key=lambda x: self._fitness(x, feas2))
                    # Inject
                    pop1[random.randint(0, len(pop1)-1)] = best2
                    pop2[random.randint(0, len(pop2)-1)] = best1
                final_feas = feas1 + feas2
            else:  # compete
                feas1 = [ind for ind in pop1 if self.sim.is_consistent(ind)]
                feas2 = [ind for ind in pop2 if self.sim.is_consistent(ind)]
                # Choose the better population
                if not feas1 and not feas2:
                    final_feas = []
                elif not feas1:
                    final_feas = feas2
                elif not feas2:
                    final_feas = feas1
                else:
                    ent1 = max((self._fitness(x, feas1) - 1.0) for x in feas1)
                    ent2 = max((self._fitness(x, feas2) - 1.0) for x in feas2)
                    final_feas = feas1 if ent1 >= ent2 else feas2

        # Post-processing: highest entropy
        if final_feas:
            best = max(final_feas, key=lambda x: self._fitness(x, final_feas))
            self.previous_feasible = final_feas[:]  # update for next move
            return best, self.evals_this
        else:
            # Fallback: best fitness (rare)
            best = max(pop1 if 'pop1' in locals() else pop, key=lambda x: self._fitness(x, []))
            self.previous_feasible = []
            return best, self.evals_this


# ====================== EXPERIMENT RUNNER (exactly 5000 games, CSV + stats) ======================
if __name__ == "__main__":
    # Load the exact same 5000 secrets
    sim = MastermindSimulator(colors=6, positions=4)
    sim.load_secrets("mastermind_5000_secrets.json")
    print("✅ Loaded fixed 5000 secrets – all algorithms use identical test set.")

    for variant in ["single", "coop", "compete"]:
        player = CottaPlayer(sim, variant=variant)
        results = []
        print(f"\n=== Running Cotta et al. (2010) – {variant.upper()} variant (5000 games) ===")

        for gid in range(5000):
            print(gid)
            player.reset()
            sim.new_game(gid)
            start_t = time.perf_counter()
            guesses = 0
            total_evals = 0

            while True:
                if len(sim.history) == 0:
                    guess = tuple([1] * sim.ell)  # fixed initial guess (as in most Cotta/Merelo papers)
                else:
                    guess, ev = player.get_next_guess()
                    total_evals += ev
                resp = sim.guess(guess)
                guesses += 1
                if resp[0] == sim.ell:
                    break

            t_taken = time.perf_counter() - start_t
            secret_list = list(sim.secret)
            results.append([gid, secret_list, guesses, total_evals, round(t_taken, 4), variant, f"{sim.ell},{sim.kappa}"])

            if gid % 500 == 0:
                print(f"  Game {gid:4d} → guesses={guesses}  evals={total_evals}  time={t_taken:.3f}s")

        # Save raw CSV
        csv_name = f"cotta_{variant}_5000games_results.csv"
        with open(csv_name, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["game_id", "secret", "guesses", "evaluations", "time_seconds", "variant", "size"])
            writer.writerows(results)

        # Compute & print summary (exactly what papers report)
        g_list = [r[2] for r in results]
        e_list = [r[3] for r in results]
        print(f"\nCotta {variant} SUMMARY (ℓ={sim.ell}, κ={sim.kappa}, 5000 games):")
        print(f"  Guesses   → mean={stats.mean(g_list):.3f}  median={stats.median(g_list):.1f}  "
              f"std={stats.stdev(g_list):.3f}  max={max(g_list)}")
        print(f"  Evals     → mean={stats.mean(e_list):.0f}  median={stats.median(e_list):.0f}  "
              f"std={stats.stdev(e_list):.0f}")
        print(f"  Time/game → mean={stats.mean([r[4] for r in results]):.3f}s")
        print(f"  → CSV saved: {csv_name}")

    print("\n🎯 All Cotta et al. (2010) variants completed. Ready for comparison with Knuth, SA, MERC, Partyński, Merelo, etc.")