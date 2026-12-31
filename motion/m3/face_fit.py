# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The 478 points that MediaPipe finds on a face, turned into the 52 face values of ARKit.

MediaPipe follows the points well, but its own small model for the 52 values hardly moves: a mouth that is wide open comes
out half open. So only the points are used. The body model has a face with 72 movements of its own. `fit` bends that face
until it lies on the points, as one and the same person in every frame, and tells how far each movement went. `Mouth` finds
the mix of jaw and mouth values that moves a face in the same way. How far the eyes and the lips are open and how high the
eyebrows are is measured between the points instead, because that is where people look first.

Lengths are centimeters, x to the character's left, y up, z to the front. Pictures have y down.
"""
from __future__ import annotations

import numpy as np

from ..m5.face_csv import SHAPES

AT = {name: i for i, name in enumerate(SHAPES)}
MOUTH = [i for i, name in enumerate(SHAPES) if name.startswith(("mouth", "jaw"))]
FLIP = np.array([1., -1., -1.])


def both(names):
    return {name + side for name in names.split() for side in "LR"}


# Movements of the body model by where they are
LIDS, BROWS = both("close down up tightLid wide"), both("browLower inner outer")
# --- fitting the face of the body model -------------------------------------------------------------------------------
ROUNDS = 5
OFF = 1.6                             # % of the width of the face: a point further off than this counts less and less
SMALL, LEVEL = .02, .02               # price of using a movement at all, and of its square
TWIN = .12                            # price of moving the two sides of the face differently
EVEN = .2                             # pull towards the neighbouring frames, in the last round
FORM, SHIFT = .0025, .3               # price of another shape of the face, and of moving single points of it
HIDDEN = .12                          # weight of a point on the side that is turned away
SIZE_PX = 130                         # a face of this height is read well. In a smaller one the points tremble more
# How much of a movement the points of MediaPipe show, measured on 1,220 drawn faces. The two sides are the same.
SHOWN = {"browLower": .35, "puff": .85, "cheek": .45, "chinB": .78, "chinT": .95, "dimple": .9, "inner": .44, "jaw": .9,
         "jawLeft": .6, "jawRight": .6, "frown": .53, "smile": .9, "funLB": .7, "funLT": .64, "funRB": .7, "funRT": .64,
         "press": .6, "puck": .69, "stretch": .69, "rollLB": .47, "rollLT": .52, "rollRB": .47, "rollRT": .52, "tight": .74,
         "towLB": .6, "towLT": .6, "towRB": .6, "towRT": .6, "lower": .68, "mouthLeft": .87, "mouthRight": .87,
         "sneer": .53, "outer": .46, "upper": .87}
# The points say nothing about these: looks to the side, cheeks drawn in, nostrils, a jaw pushed forward
UNSEEN = both("lookLeft lookRight suck nosThin nosWide") | {"thrust"}
DEAR = {"jawLeft": 6, "jawRight": 6, "mouthLeft": 6, "mouthRight": 6, "browLower": 3, "puff": 4, "sneer": 3}
# A movement that is there in nearly every frame is the shape of this face, except for these
KEPT = LIDS | both("lookLeft lookRight smile") | {"jaw"}

# --- the mouth --------------------------------------------------------------------------------------------------------
GAPS = ((13, 14), (82, 87), (312, 317))           # inner edge of the upper and lower lip: middle, right, left
GAP = .15                             # weight of the gap between the lips against everything else
# Price of a value. The plain shapes are cheap and those that only help are dear.
FEE = {"jawOpen": .01, "mouthSmile": .01, "mouthPucker": .02, "mouthFunnel": .02, "mouthClose": .4, "mouthStretch": .03,
       "mouthLowerDown": .03, "mouthUpperUp": .03, "mouthFrown": .04, "mouthDimple": .06, "mouthPress": .08,
       "mouthRoll": .06, "mouthShrug": .06, "jawForward": .1, "jawLeft": .3, "jawRight": .3, "mouthLeft": .05,
       "mouthRight": .05}
# On top of it while the lips are apart, for what belongs to a closed mouth
SHUT = {"mouthPress": 6., "mouthShrugLower": 5., "mouthShrugUpper": 4., "mouthRollLower": 4., "mouthRollUpper": 1.5,
        "mouthFrown": .8, "mouthDimple": .3, "mouthClose": 2.}
AGAINST = 6.                          # price of a pout in a grin. Half of it for a grin in a pout
KEEP = 1.5                            # pull towards the neighbouring frames
# In a wide grin the other values are used up, and what is left of the gap between the lips lands on one side of the lower
# lip. So the two sides differ as much as they do in the movements that were seen.
LOWER = 4.
SHUT_GAP = .013                       # what MediaPipe leaves between closed lips, in sizes of the face
# Somebody who smiles from the first frame to the last has no calm face to compare with. The smile then counts as the shape of
# this face: a wide mouth with raised corners. What is more than usual goes back into the smile.
GRIN = ("mouthSmile", "mouthStretch", "mouthDimple")
USUAL_WIDTH, LIFTED = .605, (-.03, 0.)            # by the distance of the outer corners of the eyes: mouth, corners above its middle
# The left and the right value of these are never used together: that widens the jaw until the teeth come through the cheek.
# movement to the left and to the right, how much of it is in the value, what is still nothing, gain
SIDEWAYS = (("jawLeft", "jawRight", .78, .12, .8), ("mouthLeft", "mouthRight", .59, .03, 1.))

# --- eyes and eyebrows ------------------------------------------------------------------------------------------------
# upper and lower lid at three places, corner at the nose, corner at the temple, middle of the iris
EYE = {"Left": ((386, 385, 387), (374, 380, 373), 362, 263, 473), "Right": ((159, 158, 160), (145, 153, 144), 133, 33, 468)}
OPEN = .32                            # height of an open eye by its width, of people in general
# inner, middle and outer part of the eyebrow, and the corners of the eye under it
EYEBROW = {"Left": ((336, 296), (334, 296), (300, 293), (263, 362)), "Right": ((107, 66), (105, 66), (70, 63), (33, 133))}
# The brows seem to go down (up) when the head tips back (forward): sizes of the face for every 10 degrees, on the same faces
LEAN = np.array([[.031, .017], [.031, .021], [.018, .021]])
RISE = np.array([[.042, .020, -.001], [.022, .042, .036]])        # browInnerUp and browOuterUp of a character, the same three
# Where a small face looks is often only noise. It jumps from frame to frame, and eyes that look somewhere do not.
# Shares of the furthest look: believed up to the first, not at all from the second
JUMPS = .07, .14
# value: movement, gain, what is still nothing
PLAIN = {"cheekPuff": ("puffL puffR", 1.6, .15), "cheekSquintLeft": ("cheekL", 1.28, .05),
         "cheekSquintRight": ("cheekR", 1.28, .05), "noseSneerLeft": ("sneerL", 1.4, .08), "noseSneerRight": ("sneerR", 1.4, .08)}


def price(table, name, usual=0.):
    """The value of the first key that the name begins with."""
    return next((value for key, value in table.items() if name.startswith(key)), usual)


class Face:
    """The face of the body model at the 478 points (`mhr_face.json`: `rest`, `move`, `form`, `normal`) and what is ours:
    `mappings/face.json` with the names of the movements, the weights of the points and the movements in each value."""

    def __init__(self, arrays, table):
        self.rest, self.move, self.form, self.normal = (np.asarray(arrays[k], np.float64) for k in ("rest", "move", "form", "normal"))
        self.names = table["movements"]
        self.pull, self.pull_mouth = (np.array(table["points"][k], np.float64) for k in ("pull", "mouth"))
        self.mix = np.array([[table["mix"][SHAPES[i]].get(name, 0.) for name in self.names] for i in MOUTH])

    def __getitem__(self, name):
        return self.names.index(name)

    def places(self, some):
        return np.array([name in some for name in self.names])

    def twins(self):
        """Pairs of the same movement on the left and on the right."""
        pairs = []
        for i, name in enumerate(self.names):
            if name.startswith(("look", "jaw", "mouth", "chin", "thrust")):
                continue
            other = name[:-2] + "R" + name[-1] if name[-2] == "L" and name[-1] in "BT" else name[:-1] + "R" if name[-1] == "L" else None
            if other in self.names:
                pairs.append((i, self.names.index(other)))
        return pairs


def rotation(turn):
    """[T,3] turns as axis times angle -> matrices."""
    angle = np.linalg.norm(turn, axis=-1)[..., None, None] + 1e-12
    x, y, z = np.moveaxis(turn / angle[..., 0], -1, 0)
    o = 0 * x
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*turn.shape[:-1], 3, 3)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def box_solve(H, b, low, high, x, sweeps):
    """The least x'Hx / 2 - b'x between `low` and `high`, all frames at once and one unknown after the other."""
    left = b - np.einsum("tij,tj->ti", H, x)
    scale = np.einsum("tii->ti", H)
    for _ in range(sweeps):
        most = 0
        for j in range(x.shape[1]):
            new = np.clip(x[:, j] + left[:, j] / scale[:, j], low[:, j], high[:, j])
            step = new - x[:, j]
            size = np.abs(step).max()
            if size > 1e-7:
                left -= H[:, :, j] * step[:, None]
                x[:, j] = new
                most = max(most, size)
        if most < 1e-4:
            break
    return x


def bell(half, width):
    k = np.exp(-.5 * (np.arange(-half, half + 1) / width) ** 2)
    return k / k.sum()


def level(a, width=1.8):
    """Every column evened out over the neighbouring frames."""
    a = np.pad(a, ((4, 4), (0, 0)), "edge")
    return np.stack([np.convolve(a[:, i], bell(4, width), "valid") for i in range(a.shape[1])], 1)


def looseness(points):
    """How little a frame can be believed, by the height of the face in it: 1 at SIZE_PX."""
    height = np.linalg.norm(points[:, 10, :2] - points[:, 152, :2], axis=1)
    return np.clip((SIZE_PX / np.maximum(height, 1)) ** 2, .6, 6)


def middle3(a):
    n = len(a)
    return np.median(np.stack([a[np.clip(np.arange(n) + d, 0, n - 1)] for d in (-1, 0, 1)]), 0)


def shaky(loose):
    return np.clip(np.sqrt(loose) - 1, 0, 1)


def calm(a, loose):
    """[T,k] of a small face evened out over time, of a large one as it is."""
    middle, w = middle3(a), shaky(loose)
    out = a * (1 - w[:, None]) + middle * w[:, None]
    for i, width in enumerate(1.5 * w):
        if width > .1:
            near = np.arange(max(0, i - 5), min(len(a), i + 6))
            k = np.exp(-.5 * (near - i) ** 2 / width ** 2)
            out[i] = (middle[near] * k[:, None]).sum(0) / k.sum()
    return out


def fit(face, uv, K, rot, ok, loose, tick):
    """How far each movement of the face went, [T,72] between 0 and 1, and the calm face [478,3]. `uv` [T,478,2] in pixels,
    `rot` as in `trust`."""
    count, names = len(uv), face.names
    used = np.flatnonzero(~face.places(UNSEEN))
    shown = np.array([SHOWN.get(k) or SHOWN.get(k[:-1]) or 1. for k in names])
    move, pull, total = (face.move * shown[:, None, None])[used], face.pull, face.pull.sum()
    dear = SMALL * np.array([DEAR.get(k) or DEAR.get(k[:-1]) or 1. for k in names])[used]
    kept = face.places(KEPT)[used]
    m = len(used)
    twin = np.zeros((len(names), len(names)))
    for a, b in face.twins():
        twin[[a, b], [a, b]] += TWIN
        twin[[a, b], [b, a]] -= TWIN
    twin = twin[np.ix_(used, used)]

    focal, center = K[0, 0], K[:2, 2]
    high = np.linalg.norm(uv[:, 10] - uv[:, 152], axis=1)
    unit = 100 / np.maximum(np.linalg.norm(uv[:, 454] - uv[:, 234], axis=1), high * .8)      # errors in % of the width
    R = FLIP[:, None] * rot
    form, shift, always = np.zeros(len(face.form)), np.zeros((478, 3)), np.zeros(m)
    X, e = face.rest, np.zeros((count, m))
    size = np.linalg.norm(face.rest[10] - face.rest[152])
    depth = focal * size / np.maximum(high / np.maximum(np.abs(R[:, 1, 1]), .5), 1)
    t = np.c_[(uv.mean(1) - center) / focal * depth[:, None], depth] - np.einsum("tij,j->ti", R, X[:468].mean(0))

    def look(part):
        """Points in the camera, how far they are off, their weights and how they follow the camera, for some frames."""
        P = np.einsum("tij,tlj->tli", R[part], X + np.einsum("tk,klj->tlj", e[part], move)) + t[part, None]
        off = (uv[part] - focal * P[..., :2] / P[..., 2:] - center) * unit[part, None, None]
        seen = np.clip((np.einsum("tj,lj->tl", -R[part, 2], face.normal) + .15) / .5, HIDDEN, 1)
        w = pull * np.minimum(1, OFF / np.maximum(np.linalg.norm(off, axis=2), 1e-6)) * seen
        J = np.zeros((*P.shape[:2], 2, 3))
        J[..., 0, 0] = J[..., 1, 1] = focal / P[..., 2]
        J[..., 2] = -focal * P[..., :2] / P[..., 2:] ** 2
        return P, off, w, J * unit[part, None, None, None]

    done = 0
    for k in range(ROUNDS):
        for it in range(3 if k else 6):
            bend = k > 0 or it > 2                      # first where the head is, then what the face does
            width = 6 + m if bend else 6
            H, b = np.zeros((count, width, width)), np.zeros((count, width))
            for start in range(0, count, 64):           # a gigabyte for 600 frames at once
                part = slice(start, start + 64)
                P, off, w, J = look(part)
                w[~ok[part]] = 0
                x, y, z = np.moveaxis(P - t[part, None], -1, 0)
                o = 0 * z
                skew = np.stack([o, z, -y, -z, o, x, y, -x, o], -1).reshape(*P.shape[:2], 3, 3)
                A = [np.einsum("tlab,tlbc->tlac", J, skew), J]
                if bend:
                    A.append(np.einsum("tlac,klc->tlak", np.einsum("tlab,tbc->tlac", J, R[part]), move))
                A = np.concatenate(A, 3)
                weighted = A * w[..., None, None]
                H[part] = np.einsum("tlai,tlaj->tij", weighted, A, optimize=True) / total
                b[part] = np.einsum("tlai,tla->ti", weighted, off, optimize=True) / total
            H[:, range(3), range(3)] += 1e-6
            H[:, range(3, 6), range(3, 6)] += 1e-9
            if bend:
                tie = EVEN * loose[:, None] if k == ROUNDS - 1 else 0 * loose[:, None]
                H[:, range(6, width), range(6, width)] += LEVEL * loose[:, None] + tie
                H[:, 6:, 6:] += twin * loose[:, None, None]
                b[:, 6:] -= (LEVEL * e + dear + e @ twin) * loose[:, None] + tie * (e - level(e))
                low, top = np.full((count, width), -np.inf), np.full((count, width), np.inf)
                low[:, 6:], top[:, 6:] = -e, 1 - e
                x = np.concatenate([np.linalg.solve(H[:, :6, :6], b[:, :6, None])[..., 0], 0 * e], 1)
                x = box_solve(H, b, low, top, x, 40)
                e = e + x[:, 6:]
            else:
                x = np.linalg.solve(H, b[..., None])[..., 0]
            R, t = rotation(x[:, :3]) @ R, t + x[:, 3:6]
            done += 1
            tick(done / (3 * ROUNDS + 3))
        if k == ROUNDS - 1:
            break
        # The shape of this face, from up to about 90 frames at once
        some = np.flatnonzero(ok)
        some = some[::max(1, len(some) // 90)]
        _, off, w, J = look(some)
        J = np.einsum("tlab,tbc->tlac", J, R[some])
        Hp = np.einsum("tl,tlai,tlaj->lij", w, J, J, optimize=True) / len(some)
        bp = np.einsum("tl,tlai,tla->li", w, J, off, optimize=True) / len(some)
        A = np.moveaxis(face.form, 0, 1)
        step = np.linalg.solve(np.einsum("lki,lij,lmj->km", A, Hp, A, optimize=True) / total + FORM * np.eye(len(form)),
                               np.einsum("lki,li->k", A, bp) / total - FORM * form)
        form = form + step
        rest = bp - np.einsum("lij,lj->li", Hp, np.einsum("k,klj->lj", step, face.form))
        hold = SHIFT * np.median(np.einsum("lii->l", Hp)[pull > 0])
        shift = shift + np.linalg.solve(Hp + hold * np.eye(3), (rest - hold * shift)[..., None])[..., 0]
        shift[pull == 0] = 0
        front = ok & (np.abs(np.degrees(np.arctan2(R[:, 0, 2], -R[:, 2, 2]))) < 45)
        usual = np.percentile(e[front if front.sum() >= 10 else ok], 20, axis=0)
        usual[kept] = 0
        always, e = always + usual, np.maximum(e - usual, 0)
        X = face.rest + np.tensordot(form, face.form, 1) + shift + np.tensordot(always, move, 1)
    out = np.zeros((count, len(names)))
    out[:, used] = e
    return out, X


class Mouth:
    """Which jaw and mouth values, 0 to 1, move a face as the movements of the body model did."""

    def __init__(self, face):
        def far(a, b):
            return np.linalg.norm(face.rest[a] - face.rest[b])

        width = far(454, 234)
        self.face, self.use = face, ~face.places(LIDS | BROWS)
        self.move = face.move[self.use] / width * 100                            # % of the width of the face
        self.wide = width / far(33, 263)
        weight = face.pull_mouth / face.pull_mouth.sum()
        n = len(MOUTH)
        A = np.einsum("ij,jkl->ikl", face.mix[:, self.use], self.move)
        self.gap = np.stack([A[:, u, 1] - A[:, d, 1] for u, d in GAPS], 1)       # how far each value opens the lips
        self.A = (A * weight[:, None]).reshape(n, -1)
        self.H = self.A @ A.reshape(n, -1).T + .01 * np.eye(n) + GAP * self.gap @ self.gap.T
        self.unit = (far(33, 263) + far(168, 2)) / 2 / width * 100               # one size of the face (`Head`)
        jaw = face.move[face["jaw"]]
        self.jaw = (jaw[13, 1] - jaw[14, 1]) / width * 100 / self.gap[self.at("jawOpen"), 0]
        self.fee = np.array([price(FEE, SHAPES[i]) for i in MOUTH])
        self.shut = np.array([price(SHUT, SHAPES[i]) for i in MOUTH])
        self.twin = np.zeros((n, n))
        for i, k in enumerate(MOUTH):
            name = SHAPES[k]
            if name.endswith("Left") and name not in ("mouthLeft", "jawLeft"):
                j, c = self.at(name[:-4] + "Right"), .5 if name.startswith(("mouthDimple", "mouthStretch", "mouthPress")) else .06
                self.twin[[i, j], [i, j]] += c
                self.twin[[i, j], [j, i]] -= c
        self.grin = A[[self.at(name + side) for name in GRIN for side in ("Left", "Right")]].sum(0)
        self.lower = [self.at("mouthLowerDownLeft"), self.at("mouthLowerDownRight")]
        self.H[np.ix_(self.lower, self.lower)] += LOWER * np.array([[1, -1], [-1, 1]])

    def at(self, name):
        return MOUTH.index(AT[name])

    def held(self, calm):
        """How much of a wide grin, 0 to 1, is in the calm face."""
        eyes = np.linalg.norm(calm[33] - calm[263])
        width = np.linalg.norm(calm[61] - calm[291]) / eyes - USUAL_WIDTH
        lift = ((calm[61] + calm[291]) / 2 - (calm[13] + calm[14]) / 2)[1] / eyes
        most = (self.grin[291] - self.grin[61])[0] / 100 * self.wide
        return np.clip(width / most, 0, 1) * np.clip((lift - LIFTED[0]) / (LIFTED[1] - LIFTED[0]), 0, 1)

    def __call__(self, e, gap, jaw, loose, held=0.):
        """`e` from `fit`, `gap` [T,3] between the lips in % of the width, `jaw` [T] how far the jaw went, `held` as above."""
        count, n = len(e), len(MOUTH)
        e = {name: e[:, i] for i, name in enumerate(self.face.names)}
        wanted = np.stack([e[name] for name in np.array(self.face.names)[self.use]], 1)
        b = np.einsum("tk,klj->tlj", wanted, self.move).reshape(count, -1) @ self.A.T + GAP * gap @ self.gap.T
        b += held * self.A @ self.grin.ravel()
        b[:, self.lower] += LOWER * (e["lowerL"] - e["lowerR"])[:, None] * [1, -1]
        b -= self.fee * np.sqrt(loose)[:, None] + np.clip((gap[:, :1] - 1) / 5, 0, 1) * self.shut
        smile = (e["smileL"] + e["smileR"]) / 2
        pout = (e["puckL"] + e["puckR"]) / 2 + (e["funLB"] + e["funLT"] + e["funRB"] + e["funRT"]) / 4
        grin, pout = np.clip((smile - .08) / .25, 0, 1), np.clip((pout - smile - .1) / .3, 0, 1)
        for i, k in enumerate(MOUTH):
            if SHAPES[k] in ("mouthFunnel", "mouthPucker"):
                b[:, i] -= AGAINST * grin
            elif SHAPES[k].startswith(("mouthSmile", "mouthStretch", "mouthDimple")):
                b[:, i] -= AGAINST / 2 * pout
        low, high, slow = np.zeros((count, n)), np.ones((count, n)), np.maximum(loose, 2)
        for left, right, share, none, gain in SIDEWAYS:
            way = calm((e[left] - e[right])[:, None], slow)[:, 0]
            for name, sign in ((left, 1), (right, -1)):
                high[:, self.at(name)] = np.clip((way * sign - none) / share * gain, 0, 1)
        # The jaw goes as far as it was seen to go: in the value it also pulls the mouth wide. Further only when the lips
        # cannot come apart without it.
        j = self.at("jawOpen")
        high[:, j] = np.clip(jaw * self.jaw + .03, 0, 1)
        H = self.H + self.twin * loose[:, None, None]
        v = box_solve(H, b, low, high, np.zeros((count, n)), 300)
        lack = np.clip((gap - v @ self.gap).mean(1) - .4, 0, 6) / self.gap[j].mean()
        high[:, j] = np.clip(high[:, j] + calm(lack[:, None], slow)[:, 0], 0, 1)
        v = box_solve(H, b, low, high, v, 300)
        tie = KEEP * loose[:, None]
        for _ in range(2):                              # not a different mix for the same mouth in every frame
            even = level(v)
            v = box_solve(H + tie[..., None] * np.eye(n), b + tie * even, low, high, v, 300)
        return v


class Head:
    """The points in the frame of the head, in pixels, and what is measured between them."""

    def __init__(self, points, rot, ok, yaw, loose):
        self.p = np.einsum("tij,tkj->tki", np.swapaxes(rot, 1, 2), points * FLIP)
        self.ok, self.yaw, self.loose = ok, yaw, loose
        self.back = np.degrees(np.arcsin(np.clip(rot[:, 1, 2], -1, 1))) / 10             # tipped back, in 10 degrees
        self.size = np.maximum((self.far(33, 263) + self.far(168, 2)) / 2, 1e-6)

    def far(self, a, b):
        return np.linalg.norm(self.p[:, a] - self.p[:, b], axis=1)

    def front(self, degrees, more=True):
        some = self.ok & (np.abs(self.yaw) < degrees) & more
        return some if some.sum() >= 10 else self.ok

    def steady(self, a):
        w = shaky(self.loose)
        return a * (1 - w) + middle3(a) * w

    def eye(self, side):
        """How far the eye is open (1: as usual when it is open) and where it looks, in widths of the eye: out and up."""
        upper, lower, inner, outer, iris = EYE[side]
        width = np.maximum(self.far(inner, outer), 1e-6)
        ratio = self.steady(np.mean([self.far(u, d) for u, d in zip(upper, lower)], 0) / width)
        # Half of the widest this person opens them and half of what is usual, or eyes that are narrow all the time would stare
        wide = np.clip((np.percentile(ratio[self.front(40)], 97) + OPEN) / 2, .27, .37)
        across = (self.p[:, outer] - self.p[:, inner]) / width[:, None]
        off = (self.p[:, iris] - (self.p[:, inner] + self.p[:, outer]) / 2) / width[:, None]
        left = self.steady((off * across).sum(1) * (1 if side == "Left" else -1))        # to the character's left
        return np.clip((ratio - .06) / (wide - .06), 0, 1.3), left, self.steady(off[:, 1])

    def brow(self, side):
        """How much higher than usual the inner, middle and outer part of the eyebrow are, in sizes of the face."""
        *parts, eye = EYEBROW[side]
        base = self.p[:, eye, 1].mean(1)
        height = np.stack([(self.p[:, part, 1].mean(1) - base) / self.size for part in parts], 1)
        height += np.maximum(self.back, 0)[:, None] * LEAN[:, 0] + np.minimum(self.back, 0)[:, None] * LEAN[:, 1]
        return height - np.median(height[self.front(45, np.abs(self.back) < 2.5)], 0)

    def lips(self):
        return np.stack([self.far(u, d) for u, d in GAPS], 1) / self.size[:, None]


def together(a, b):
    """Both eyes look the same way. Where they do not agree, the one that moved less is right."""
    w = np.clip((np.abs(a - b) - .08) / .12, 0, 1)
    return (a + b) / 2 * (1 - w) + np.where(np.abs(a) < np.abs(b), a, b) * w


def sure(look, seen, loose):
    """How far to believe where the eyes look, [T] from 0 to 1. `look` [T,2] in shares of the furthest, `seen` [T] bool."""
    middle = seen[1:-1] & seen[:-2] & seen[2:]
    if not middle.any():
        return np.ones(len(look))
    jump = np.median(np.abs(look[1:-1] - (look[:-2] + look[2:]) / 2)[middle], 0).max()
    return 1 - shaky(loose) * np.clip((jump - JUMPS[0]) / (JUMPS[1] - JUMPS[0]), 0, 1)


def soft(a):
    return np.convolve(np.pad(a, 4, "edge"), bell(4, 1.2), "valid")


def values(face, points, K, rot, ok, yaw, tick=lambda share: None):
    """The 52 values [T,52] of each frame by itself. `points` [T,478,3] in pixels, `rot`, `ok` and `yaw` as in `face.py`.
    `tick` hears how much is done, 0 to 1: this takes about a second for 12 frames."""
    count, loose = len(points), looseness(points)
    e, calm_face = fit(face, points[..., :2], K, rot, ok & (np.abs(yaw) < 60), loose, lambda share: tick(.8 * share))
    head, mouth = Head(points, rot, ok, yaw, loose), Mouth(face)
    v = np.zeros((count, len(SHAPES)))
    for name, (movements, gain, none) in PLAIN.items():
        v[:, AT[name]] = np.clip((e[:, [face[k] for k in movements.split()]].mean(1) * gain - none) / (1 - none), 0, 1)

    gap, jaw = calm(head.lips(), loose), e[:, face["jaw"]]
    closed = gap[:, 0] < .02
    if closed.sum() >= 5:                               # the jaw of a closed mouth is the length of this chin
        jaw = jaw - np.median(jaw[closed])
    v[:, MOUTH] = mouth(e, np.maximum(gap - SHUT_GAP, 0) * mouth.unit, np.maximum(jaw, 0), loose, mouth.held(calm_face))

    H, inner = RISE @ RISE.T + 1e-4 * np.eye(2), []
    for side in EYE:
        up = head.brow(side)
        up = np.sign(up) * np.maximum(np.abs(up) - .008, 0)
        x = box_solve(np.repeat(H[None], count, 0), up @ RISE.T, np.zeros((count, 2)), np.ones((count, 2)), np.zeros((count, 2)), 60)
        inner.append(x[:, 0])
        v[:, AT["browOuterUp" + side]] = x[:, 1]
        v[:, AT["browDown" + side]] = np.clip(-up[:, :2].mean(1) / .05, 0, 1) * .8
    v[:, AT["browInnerUp"]] = (inner[0] + inner[1]) / 2

    eyes = {side: head.eye(side) for side in EYE}
    left, up = (together(eyes["Left"][i], eyes["Right"][i]) for i in (1, 2))
    awake = np.minimum(eyes["Left"][0], eyes["Right"][0]) > .45
    trusted = sure(np.stack([left / .22, up / .16], 1), ok & awake, loose)
    if awake.sum() >= 3:                                # closed eyes look between where they did before and will after
        front, seen = awake & (np.abs(yaw) < 30), np.flatnonzero(awake)
        ahead, straight = (np.median(left[front]), np.median(up[front])) if front.sum() >= 8 else (0, .02)
        left, up = (np.interp(np.arange(count), seen, a[seen]) for a in (left, up))
        left, up = left - ahead / 2, up - straight
    else:
        left, up = 0 * left, 0 * up
    left, up = (np.sign(a) * np.maximum(np.abs(a) - .12, 0) / .88 * trusted
                for a in (np.clip(left / .22, -1, 1), np.clip(up / .16, -1, 1)))
    v[:, AT["eyeLookOutLeft"]] = v[:, AT["eyeLookInRight"]] = np.maximum(left, 0)
    v[:, AT["eyeLookInLeft"]] = v[:, AT["eyeLookOutRight"]] = np.maximum(-left, 0)
    smile = soft(np.clip((v[:, AT["mouthSmileLeft"]] + v[:, AT["mouthSmileRight"]]) / 2 * 1.2, 0, 1))
    for side, (open_, _, _) in eyes.items():
        down, close = np.maximum(-up, 0) * np.clip(open_ * 1.5, 0, 1), np.clip(1 - open_, 0, 1)
        half = soft(close)
        squint = smile * np.clip(half / .35, 0, 1) * np.clip((1 - half) / .4, 0, 1)       # half closed by a smile
        v[:, AT["eyeLookDown" + side]], v[:, AT["eyeLookUp" + side]] = down, np.maximum(up, 0)
        v[:, AT["eyeSquint" + side]] = squint
        v[:, AT["eyeWide" + side]] = np.clip((open_ - 1.08) / .15, 0, 1)
        # On a character a squint closes the eye by .19 already, and a look down by .25
        v[:, AT["eyeBlink" + side]] = np.clip((close - .19 * squint - .25 * down) / .95, 0, 1)
    v[:, AT["mouthClose"]] = np.minimum(v[:, AT["mouthClose"]], v[:, AT["jawOpen"]])      # or the lips cross
    return v
