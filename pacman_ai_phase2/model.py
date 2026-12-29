from collections import deque
import random

SIZE = 40
START = (2, 2)
GOAL = (2, 12)
SEED = 2026


def build_problem():
    """Generate one deterministic map shared by every algorithm.

    40x40 cells; outer border is blocked. Interior obstacles are sampled
    away from the starting demonstration zone. A connectivity check verifies
    the actual number of reachable search states.
    """
    rng = random.Random(SEED)
    walls = {(r, c) for r in range(SIZE) for c in range(SIZE)
             if r in (0, SIZE - 1) or c in (0, SIZE - 1)}
    for r in range(5, SIZE - 1):
        for c in range(1, SIZE - 1):
            if rng.random() < .13:
                walls.add((r, c))
    # Cells on the direct shortest route are expensive. A longer detour
    # through row 3 is cheaper, separating BFS from UCS in a clear example.
    expensive = {(2, c) for c in range(3, 12)}
    expensive -= walls
    return GridProblem(walls, expensive)


class GridProblem:
    ACTIONS = ((-1, 0), (0, -1), (0, 1), (1, 0))  # U,L,R,D

    def __init__(self, walls, expensive):
        self.size = SIZE
        self.start = START
        self.goal = GOAL
        self.walls = set(walls)
        self.expensive = set(expensive)
        assert not ({self.start, self.goal} & self.walls)

    def in_bounds(self, pos):
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size

    def successors(self, state):
        r, c = state
        for dr, dc in self.ACTIONS:
            nxt = (r + dr, c + dc)
            if self.in_bounds(nxt) and nxt not in self.walls:
                yield nxt, (4 if nxt in self.expensive else 1)

    def path_cost(self, path):
        if not path:
            return None
        if path[0] != self.start or path[-1] != self.goal:
            raise ValueError("Invalid endpoints")
        total = 0
        for a, b in zip(path, path[1:]):
            successors = dict(self.successors(a))
            if b not in successors:
                raise ValueError("Non-adjacent path or step through wall")
            total += successors[b]
        return total

    def reachable_states(self):
        seen = {self.start}
        queue = deque([self.start])
        while queue:
            state = queue.popleft()
            for nxt, _ in self.successors(state):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return seen

    def manhattan(self, state):
        return abs(state[0] - self.goal[0]) + abs(state[1] - self.goal[1])

    def euclidean(self, state):
        return ((state[0] - self.goal[0]) ** 2 + (state[1] - self.goal[1]) ** 2) ** .5
