"""FourRoomDistractors (paper §B a), rebuilt from its description.

A 224 x 224 px world split into four rooms by a vertical and a horizontal wall. Each of the four
half-walls between neighbouring rooms has one door; every door is closed independently with
probability 0.5 at reset, resampled until the rooms stay connected, so the route between rooms
changes across episodes. The ego dot moves 2.5 px per step under a 2D velocity command in [-1, 1]^2.
A distractor dot of the same speed moves under a smooth random policy that ignores the ego and
teleports to a random free spot at Poisson-distributed intervals (mean 35 steps).

Data: per-episode mixture of a heavily noised shortest-path expert (new goal whenever it reaches
the current one) and a smooth random-exploration policy. Everything is vectorised over episodes;
frames are rendered on the GPU from the state, so no images are stored.

Assumptions where the paper is silent: wall thickness 4 px, door gap 24 px, dot radius 4 px,
success radius 8 px, the four-door layout described above.
"""
import numpy as np
import torch

W = 224.0
SPEED = 2.5
WALL = (110.0, 114.0)          # wall band, both walls
GAP = 24.0
R = 4.0
# Door centres: 0 vertical wall top half, 1 vertical bottom, 2 horizontal left, 3 horizontal right.
DOORS = np.array([[112.0, 55.0], [112.0, 169.0], [55.0, 112.0], [169.0, 112.0]])
# Rooms: 0 TL, 1 TR, 2 BL, 3 BR (x right, y down). Door -> rooms it joins.
DOOR_ROOMS = [(0, 1), (2, 3), (0, 2), (1, 3)]
TELEPORT_MEAN = 35.0


def room_of(p):
    return (p[..., 0] >= 112).astype(int) + 2 * (p[..., 1] >= 112).astype(int)


def solid(p, doors):
    """p (N, 2), doors (N, 4) bool open. True where a dot of radius R overlaps a wall."""
    x, y = p[:, 0], p[:, 1]
    lo, hi = WALL[0] - R, WALL[1] + R
    in_v = (x > lo) & (x < hi)
    in_h = (y > lo) & (y < hi)
    gap_v0 = doors[:, 0] & (np.abs(y - DOORS[0, 1]) < GAP / 2 - R)
    gap_v1 = doors[:, 1] & (np.abs(y - DOORS[1, 1]) < GAP / 2 - R)
    gap_h0 = doors[:, 2] & (np.abs(x - DOORS[2, 0]) < GAP / 2 - R)
    gap_h1 = doors[:, 3] & (np.abs(x - DOORS[3, 0]) < GAP / 2 - R)
    wall_v = in_v & ~(gap_v0 | gap_v1)
    wall_h = in_h & ~(gap_h0 | gap_h1)
    border = (x < R) | (x > W - R) | (y < R) | (y > W - R)
    return wall_v | wall_h | border


def move(p, d, doors):
    """Axis-separated move with wall sliding. Returns new positions and a blocked flag."""
    q = p.copy()
    tx = q.copy()
    tx[:, 0] += d[:, 0]
    okx = ~solid(tx, doors)
    q[okx, 0] = tx[okx, 0]
    ty = q.copy()
    ty[:, 1] += d[:, 1]
    oky = ~solid(ty, doors)
    q[oky, 1] = ty[oky, 1]
    return q, ~(okx & oky)


def sample_doors(rng, n):
    """Each door closed w.p. 0.5, resampled until the 4-room cycle is connected (<= 1 closed)."""
    doors = np.zeros((n, 4), bool)
    todo = np.ones(n, bool)
    while todo.any():
        k = todo.sum()
        doors[todo] = rng.random((k, 4)) >= 0.5
        todo = (~doors).sum(1) > 1
    return doors


def sample_free(rng, n, rooms=None):
    rooms = rng.integers(0, 4, n) if rooms is None else rooms
    ox = np.where(rooms % 2 == 1, WALL[1], 0.0)
    oy = np.where(rooms // 2 == 1, WALL[1], 0.0)
    span = WALL[0] - 2 * R - 4
    return np.stack([ox + R + 2 + rng.random(n) * span, oy + R + 2 + rng.random(n) * span], 1)


def room_path(doors, a, b):
    """Shortest door sequence from room a to b (BFS on the 4-cycle). Returns list of door ids."""
    if a == b:
        return []
    from collections import deque
    prev = {a: None}
    q = deque([a])
    while q:
        r = q.popleft()
        for d, (u, v) in enumerate(DOOR_ROOMS):
            if not doors[d] or r not in (u, v):
                continue
            nxt = v if r == u else u
            if nxt not in prev:
                prev[nxt] = (r, d)
                q.append(nxt)
    path, r = [], b
    while prev.get(r):
        r, d = prev[r]
        path.insert(0, d)
    return path


def door_side(d, room):
    """Point 10 px from door d's centre, on `room`'s side."""
    c = DOORS[d].copy()
    if d < 2:
        c[0] += -10 if room % 2 == 0 else 10
    else:
        c[1] += -10 if room // 2 == 0 else 10
    return c


class Expert:
    """Noised shortest-path expert, vectorised. Picks a new goal on arrival."""

    def __init__(self, rng, doors, noise=0.6):
        self.rng, self.doors, self.noise = rng, doors, noise
        self.goal = None
        self.stage = np.zeros(len(doors), int)  # 0: approach near side of next door, 1: cross it

    def act(self, ego, active):
        n = len(ego)
        if self.goal is None:
            self.goal = sample_free(self.rng, n)
        reached = np.linalg.norm(ego - self.goal, axis=1) < 6
        if reached.any():
            self.goal[reached] = sample_free(self.rng, reached.sum())
            self.stage[reached] = 0
        target = self.goal.copy()
        rooms = room_of(ego)
        groom = room_of(self.goal)
        for i in np.where(active & (rooms != groom))[0]:
            path = room_path(self.doors[i], rooms[i], groom[i])
            if not path:
                continue
            d = path[0]
            u, v = DOOR_ROOMS[d]
            nxt = v if rooms[i] == u else u
            near, far = door_side(d, rooms[i]), door_side(d, nxt)
            if self.stage[i] == 0 and np.linalg.norm(ego[i] - near) < 4:
                self.stage[i] = 1
            target[i] = far if self.stage[i] == 1 else near
        self.stage[rooms == groom] = 0
        # Leaving the door: once in the next room, start from stage 0 for the following door.
        delta = target - ego
        dirn = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6)
        a = dirn + self.noise * self.rng.standard_normal((n, 2))
        return clip_action(a)


class Explorer:
    """Smooth random exploration: heading random walk at full speed."""

    def __init__(self, rng, n, turn=0.35):
        self.rng, self.turn = rng, turn
        self.theta = rng.random(n) * 2 * np.pi

    def act(self, blocked=None):
        self.theta += self.turn * self.rng.standard_normal(len(self.theta))
        if blocked is not None:
            self.theta[blocked] += np.pi * (0.5 + self.rng.random(blocked.sum()))
        return np.stack([np.cos(self.theta), np.sin(self.theta)], 1)


def clip_action(a):
    a = np.clip(a, -1, 1)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1.0)


def collect(n_episodes, steps=400, seed=0, expert_frac=0.5):
    """Roll out episodes. Returns dict of flat arrays in the shared source format:
    states (N, 4) [ego xy, distractor xy], doors (N, 4) uint8, actions (N, 2), terminals (N,),
    expert (N,) uint8 (which ego policy produced the episode)."""
    rng = np.random.default_rng(seed)
    E = n_episodes
    doors = sample_doors(rng, E)
    ego = sample_free(rng, E)
    dis = sample_free(rng, E)
    is_expert = rng.random(E) < expert_frac
    expert = Expert(rng, doors)
    explorer = Explorer(rng, E)
    dist_pol = Explorer(rng, E, turn=0.25)
    S = np.zeros((E, steps, 4), np.float32)
    A = np.zeros((E, steps, 2), np.float32)
    blocked_e = np.zeros(E, bool)
    blocked_d = np.zeros(E, bool)
    for t in range(steps):
        S[:, t, :2], S[:, t, 2:] = ego, dis
        a = np.where(is_expert[:, None], expert.act(ego, is_expert), clip_action(explorer.act(blocked_e)))
        A[:, t] = a
        ego, blocked_e = move(ego, SPEED * a, doors)
        dis, blocked_d = move(dis, SPEED * dist_pol.act(blocked_d), doors)
        tele = rng.random(E) < 1.0 / TELEPORT_MEAN
        if tele.any():
            dis[tele] = sample_free(rng, tele.sum())
    term = np.zeros((E, steps), np.float32)
    term[:, -1] = 1
    return {
        "states": S.reshape(-1, 4),
        "doors": np.repeat(doors[:, None], steps, 1).reshape(-1, 4).astype(np.uint8),
        "actions": A.reshape(-1, 2),
        "terminals": term.reshape(-1),
        "expert": np.repeat(is_expert[:, None], steps, 1).reshape(-1).astype(np.uint8),
    }


# ----------------------------------------------------------------------------------------------
# Rendering (torch, batched, any device)
# ----------------------------------------------------------------------------------------------
_GRID = {}


def render(states, doors, size=224):
    """states (..., 4) [ego xy, distractor xy], doors (..., 4) -> uint8 (..., size, size, 3)."""
    lead = states.shape[:-1]
    s = states.reshape(-1, 4).float()
    d = doors.reshape(-1, 4).bool()
    key = (size, s.device)
    if key not in _GRID:
        c = (torch.arange(size, device=s.device, dtype=torch.float32) + 0.5) * (W / size)
        _GRID[key] = torch.meshgrid(c, c, indexing="xy")  # X[i, j] = x of column j, Y = y of row i
    X, Y = _GRID[key]
    X, Y = X[None], Y[None]
    in_v = (X >= WALL[0]) & (X <= WALL[1])
    in_h = (Y >= WALL[0]) & (Y <= WALL[1])
    g = GAP / 2
    gv0 = d[:, 0, None, None] & ((Y - DOORS[0, 1]).abs() < g)
    gv1 = d[:, 1, None, None] & ((Y - DOORS[1, 1]).abs() < g)
    gh0 = d[:, 2, None, None] & ((X - DOORS[2, 0]).abs() < g)
    gh1 = d[:, 3, None, None] & ((X - DOORS[3, 0]).abs() < g)
    wall = (in_v & ~(gv0 | gv1)) | (in_h & ~(gh0 | gh1))
    rad = max(R, 1.5 * W / size)
    ego = ((X - s[:, 0, None, None]) ** 2 + (Y - s[:, 1, None, None]) ** 2) <= rad**2
    dis = ((X - s[:, 2, None, None]) ** 2 + (Y - s[:, 3, None, None]) ** 2) <= rad**2
    img = torch.full((len(s), size, size, 3), 235, dtype=torch.uint8, device=s.device)
    img[wall] = torch.tensor([60, 60, 60], dtype=torch.uint8, device=s.device)
    img[dis] = torch.tensor([40, 90, 230], dtype=torch.uint8, device=s.device)
    img[ego] = torch.tensor([220, 40, 40], dtype=torch.uint8, device=s.device)
    return img.reshape(*lead, size, size, 3)


# ----------------------------------------------------------------------------------------------
# Planning environment (single episode)
# ----------------------------------------------------------------------------------------------
class FourRoomEnv:
    """Closed-loop evaluation env. A task is a start and goal state from a held-out expert episode."""

    success_radius = 8.0

    def __init__(self, img=224, seed=0, device="cpu"):
        self.img, self.device = img, device
        self.rng = np.random.default_rng(seed)

    def reset(self, task):
        self.doors = task["doors"][None].astype(bool)
        self.ego = task["start"][None, :2].astype(np.float64)
        self.dis = task["start"][None, 2:].astype(np.float64)
        self.goal = task["goal"][:2].astype(np.float64)
        self.dist_pol = Explorer(self.rng, 1, turn=0.25)
        self.blocked = np.zeros(1, bool)
        return self.obs(), self.render_state(task["goal"])

    def render_state(self, state):
        st = torch.as_tensor(np.asarray(state, np.float32), device=self.device)
        return {"pixels": render(st, torch.as_tensor(self.doors[0], device=self.device), self.img)}

    def obs(self):
        return self.render_state(np.concatenate([self.ego[0], self.dis[0]]))

    def step(self, action):
        a = clip_action(np.asarray(action, np.float64).reshape(1, 2))
        self.ego, _ = move(self.ego, SPEED * a, self.doors)
        self.dis, self.blocked = move(self.dis, SPEED * self.dist_pol.act(self.blocked), self.doors)
        if self.rng.random() < 1.0 / TELEPORT_MEAN:
            self.dis = sample_free(self.rng, 1)
        return self.obs()

    def success(self):
        return bool(np.linalg.norm(self.ego[0] - self.goal) <= self.success_radius)


def make_tasks(data, n, gap=75, seed=0):
    """Start/goal pairs `gap` steps apart in held-out expert episodes, two rooms apart (diagonal)."""
    rng = np.random.default_rng(seed)
    S, D, T, X = data["states"], data["doors"], data["terminals"], data["expert"]
    ends = np.where(T > 0)[0]
    starts = np.concatenate([[0], ends[:-1] + 1])
    cands = []
    for s0, e in zip(starts, ends):
        if not X[s0]:
            continue
        for t in range(s0, e - gap + 1, 5):
            r0, r1 = room_of(S[t, :2]), room_of(S[t + gap, :2])
            if r0 + r1 == 3:  # TL<->BR or TR<->BL
                cands.append(t)
    if len(cands) < n:
        raise RuntimeError(f"only {len(cands)} candidate tasks; collect more held-out episodes")
    pick = rng.choice(cands, n, replace=False)
    return [{"start": S[t], "goal": S[t + gap], "doors": D[t]} for t in pick]
