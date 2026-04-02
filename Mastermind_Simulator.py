import json
import random
from collections import Counter
from typing import Tuple, List, Optional
from itertools import product


class MastermindSimulator:
    """
    ONE SHARED Mastermind Simulator
    """

    def __init__(self, colors: int = 6, positions: int = 4, seed: int = 42):
        self.kappa = colors  # κ = number of colors (1..κ)
        self.ell = positions  # ℓ = number of pegs
        self.seed = seed
        random.seed(seed)

        # Pre-generate the exact same 5000 secrets once
        self.all_secrets: List[Tuple[int, ...]] = []
        self.generate_fixed_secrets(5000)

        # Current game state
        self.secret: Optional[Tuple[int, ...]] = None
        self.history: List[Tuple[Tuple[int, ...], Tuple[int, int]]] = []
        self.valid = [[True] * (self.kappa + 1) for _ in range(self.ell)]
        self.endgame = False
        self.game_count = 0

    def generate_fixed_secrets(self, n: int = 5000):
        for _ in range(n):
            code = tuple(random.randint(1, self.kappa) for _ in range(self.ell))
            self.all_secrets.append(code)

    def new_game(self, game_idx: Optional[int] = None) -> Tuple[int, ...]:
        """Start a new game with a fixed secret from the 5000 list."""
        if game_idx is None:
            game_idx = self.game_count % len(self.all_secrets)
        self.secret = self.all_secrets[game_idx]
        self.history = []
        self.valid = [[True] * (self.kappa + 1) for _ in range(self.ell)]
        self.endgame = False
        self.game_count += 1
        return self.secret

    @staticmethod
    def response(guess: Tuple[int, ...], secret: Tuple[int, ...]) -> Tuple[int, int]:
        """h(g, s) → (black, white) — exact definition used in all previous papers."""
        n = len(guess)
        black = sum(g == s for g, s in zip(guess, secret))
        guess_count = Counter(guess)
        secret_count = Counter(secret)
        common = sum(min(guess_count[c], secret_count[c]) for c in guess_count)
        white = common - black
        return black, white

    def guess(self, code: Tuple[int, ...]) -> Tuple[int, int]:
        """Play a guess, get response, update history + valid[][] pruning."""
        if self.secret is None:
            raise ValueError("Call new_game() first!")
        resp = self.response(code, self.secret)
        self.history.append((code, resp))
        self._update_valid(code, resp)
        return resp

    def _update_valid(self, guess: Tuple[int, ...], resp: Tuple[int, int]):
        b, w = resp
        if b + w == 0:
            for i in range(self.ell):
                for c in set(guess):
                    self.valid[i][c] = False
        elif b == 0 and w > 0:
            for i, c in enumerate(guess):
                self.valid[i][c] = False
        elif b + w == self.ell:
            used = set(guess)
            for i in range(self.ell):
                for c in range(1, self.kappa + 1):
                    if c not in used:
                        self.valid[i][c] = False
            self.endgame = True

    def is_consistent(self, candidate: Tuple[int, ...], history: Optional[List] = None) -> bool:
        """Core consistency check — used in all papers"""
        if history is None:
            history = self.history
        for guess, observed in history:
            if self.response(guess, candidate) != observed:
                return False
        return True

    def get_consistent_set(self, max_size: int = 50) -> List[Tuple[int, ...]]:
        """Fast consistent set (uses valid[][] pruning). Set max_size=0 for full."""
        consistent = []
        for code in self._generate_candidates():
            if len(consistent) >= max_size > 0:
                break
            if self.is_consistent(code):
                consistent.append(code)
        return consistent

    def _generate_candidates(self):
        """Generator respecting valid[][] — huge speedup for (8,12)."""
        ranges = [[c for c in range(1, self.kappa + 1) if self.valid[i][c]]
                  for i in range(self.ell)]
        return product(*ranges)

    def save_secrets(self, filename: str = "mastermind_5000_secrets.json"):
        """Save the fixed 5000 secrets so EVERY algorithm uses the exact same set."""
        with open(filename, "w") as f:
            json.dump([list(code) for code in self.all_secrets], f)

    def load_secrets(self, filename: str = "mastermind_5000_secrets.json"):
        """Load the saved secrets (run this in every algorithm)."""
        with open(filename) as f:
            data = json.load(f)
            self.all_secrets = [tuple(code) for code in data]


# ====================== ONE-TIME SETUP ======================
if __name__ == "__main__":
    '''
    Before testing any of the algorithms start this program one time 
    in order to generate a group of codes, which will be used for testing
    '''

    sim = MastermindSimulator(colors=6, positions=4)
    sim.save_secrets("mastermind_5000_secrets.json")
    print("✅ Saved 5000 fixed secrets to mastermind_5000_secrets.json")
    print(f"   colors={sim.kappa}, pegs={sim.ell} | Ready for all algorithms!")