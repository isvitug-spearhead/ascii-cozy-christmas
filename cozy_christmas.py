"""
A cozy ASCII Christmas room in Python: fireplace, tree, and a sleeping cat.

Setup:            pip install -r requirements.txt
Play in terminal: python cozy_christmas.py                    (Ctrl+C to stop)
                  Looks best maximised, at 50% to 80% zoom.
Save a video:     python cozy_christmas.py --save cozy.mp4
Save a GIF:       python cozy_christmas.py --save cozy.gif

How one frame is made:
  1. ROOM    shoot one ray per character cell to find the wall, floor or
             furniture behind it (flat things)
  2. POINTS  scatter thousands of points over the tree, cat and decorations,
             and project them onto the same grid (soft things)
  3. LIGHT   colour of a cell = its own colour x the light that reaches it
  4. SHADE   brighter cell -> denser character   (. , : ; + * x o # % @)
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ================================================================ settings
MESSAGE = "MERRY CHRISTMAS"
RAMP = " .,:;+*xo#%@"                 # dark -> bright
SECONDS = 16
FPS = 30

# When each part of the story happens, in seconds.
FIRE_AT, TREE_AT, LIGHTS_AT, STAR_AT, GIFTS_AT, MESSAGE_AT = 0.0, 1.6, 5.2, 7.2, 7.8, 9.6

WALL, PANEL, BRICK = (112, 78, 98), (118, 74, 52), (164, 82, 62)
FLOOR, WOOD, DARK_WOOD = (150, 92, 56), (186, 126, 76), (92, 58, 40)
RUG, CREAM = (150, 30, 44), (236, 214, 176)
GREEN, FROST, GOLD, RED = (46, 158, 82), (200, 236, 216), (255, 206, 92), (214, 48, 62)
CAT, CAT_STRIPE, CAT_LIGHT = (214, 210, 222), (112, 106, 130), (255, 250, 244)
BULBS = [(255, 92, 92), (255, 206, 92), (98, 176, 255), (240, 130, 255), (120, 240, 140)]
GIFTS = [((214, 48, 62), GOLD), ((52, 108, 226), (240, 240, 250)), ((236, 236, 244), RED)]

# Positions. x = right, y = up, z = towards the viewer. The back wall is z = 0.
ROOM_HEIGHT = 3.3
TREE = np.array([-0.90, 0.0, 1.0])
FIRE = np.array([1.05, 0.45, 0.95])
CAT_POS = np.array([0.46, 0.0, 2.25])
RUG_POS, RUG_SIZE = (0.36, 2.2), (1.12, 0.88)
TIERS, TREE_LOW, TREE_TOP = 6, 0.40, 2.28

# Two versions of the room: (half of its width, middle of the window).
# The tall one is for the video, the wide one fills a landscape screen.
TALL_ROOM = (2.35, TREE[0])
WIDE_ROOM = (3.95, -2.72)


# ================================================================ helpers
def ease_out(x):
    """Fast start, gentle stop."""
    return 1 - (1 - np.clip(x, 0, 1)) ** 3


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def hash01(a, b):
    """A repeatable random number per (a, b) pair, e.g. one per brick."""
    return np.abs(np.sin(a * 12.9898 + b * 78.233) * 43758.5453) % 1


_LATTICE = np.random.default_rng(3).random((64, 64))


def noise(x, y):
    """Smooth random bumps between 0 and 1. Used for the flames."""
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    g = lambda i, j: _LATTICE[(yi + j) % 64, (xi + i) % 64]
    return ((g(0, 0) * (1 - fx) + g(1, 0) * fx) * (1 - fy)
            + (g(0, 1) * (1 - fx) + g(1, 1) * fx) * fy)


# ================================================================ 1. ROOM
# Each paint function gets hit positions and returns (colour, texture, glow).
# texture scales the light that arrives; glow is light the surface gives off.
def plain(rgb):
    def paint(p, t):
        return np.tile(np.array(rgb, float), (len(p), 1)), np.ones(len(p)), np.zeros(len(p))
    return paint


def paint_wall(p, t):
    """Wood panels below, patterned wallpaper above."""
    along = np.where(p[:, 2] > 0.001, p[:, 2], p[:, 0])     # side walls run along z
    low = p[:, 1] < 0.95
    colour = np.where(low[:, None], PANEL, WALL).astype(float)
    groove = (along % 0.30) < 0.045
    diamond = (np.abs((along % 0.36) - 0.18) / 0.18
               + np.abs((p[:, 1] % 0.44) - 0.22) / 0.22) < 0.34
    texture = np.where(low, np.where(groove, 0.45, 1.0), np.where(diamond, 1.45, 0.95))
    texture = np.where(np.abs(p[:, 1] - 0.95) < 0.04, 1.6, texture)
    return colour, texture, np.zeros(len(p))


def paint_floor(p, t):
    """Wooden planks, a round rug, and soft shadows under objects."""
    x, z = p[:, 0], p[:, 2]
    plank = np.floor(x / 0.27)
    texture = 0.75 + 0.45 * hash01(plank, np.floor(z / 1.3 + hash01(plank, 1) * 3))
    texture = np.where(x % 0.27 < 0.03, 0.4, texture)
    colour = np.tile(np.array(FLOOR, float), (len(p), 1))

    dx, dz = (x - RUG_POS[0]) / RUG_SIZE[0], (z - RUG_POS[1]) / RUG_SIZE[1]
    r = np.hypot(dx, dz)
    petals = np.cos(np.arctan2(dz, dx) * 12)
    pale = ((r > 0.90) & (r < 1.0)) | (np.abs(r - 0.70 - 0.045 * petals) < 0.045)
    rug = r < 1.0
    colour[rug] = RUG
    colour[rug & pale] = CREAM
    texture = np.where(rug, np.where(pale, 0.85, 1.05), texture)

    for cx, cz, size in ((CAT_POS[0], CAT_POS[2] + 0.12, 0.52), (TREE[0], TREE[2], 0.62),
                         (-1.05, 1.95, 0.45), (WIDE_ROOM[1], 1.0, 0.70)):
        texture = texture * (1 - 0.6 * np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / size ** 2 * 1.6))
    return colour, texture, np.zeros(len(p))


def paint_ceiling(p, t):
    texture = np.where(p[:, 0] % 0.4 < 0.05, 0.4, 0.8)
    return np.tile(np.array(DARK_WOOD, float), (len(p), 1)), texture, np.zeros(len(p))


def paint_brick(p, t):
    row = np.floor(p[:, 1] / 0.17)
    x = p[:, 0] + p[:, 2] + (row % 2) * 0.17
    texture = 0.70 + 0.50 * hash01(np.floor(x / 0.34), row)
    mortar = (x % 0.34 < 0.035) | (p[:, 1] % 0.17 < 0.042)
    return (np.tile(np.array(BRICK, float), (len(p), 1)),
            np.where(mortar, 0.38, texture), np.zeros(len(p)))


def window_paint(middle):
    """A snowy night: moon, hills and falling snow. It glows on its own."""
    def paint(p, t):
        x, y = p[:, 0] - middle, p[:, 1] - 1.45
        colour = np.tile(np.array((70, 104, 190), float), (len(p), 1))
        glow = 0.20 + 0.10 * (1 - y / 1.3)
        hill = y < 0.34 + 0.09 * np.sin(x * 5 + 1) + 0.05 * np.sin(x * 11)
        colour[hill], glow[hill] = (168, 194, 240), 0.50
        moon = np.hypot(x - 0.40, y - 1.04) < 0.115
        colour[moon], glow[moon] = (255, 246, 214), 1.0
        column = np.floor(x / 0.055)
        fall = (y + t * (0.16 + 0.12 * hash01(column, 5)) + hash01(column, 2) * 3) % 0.62
        flake = (fall < 0.05) & (hash01(column, 9) < 0.55)
        colour[flake], glow[flake] = (235, 242, 255), 0.75
        return colour, np.zeros(len(p)), glow
    paint.moves = True                      # must be painted again for every frame
    return paint


def make_boxes(half_width, window_x):
    """Everything rectangular: (low corner, high corner, paint function)."""
    mantel, wood, dark = plain(WOOD), plain((150, 98, 60)), plain((70, 44, 34))
    boxes = [
        ((0.25, 0, 0), (0.56, 1.15, 0.45), paint_brick),           # fireplace pillars
        ((1.54, 0, 0), (1.85, 1.15, 0.45), paint_brick),
        ((0.56, 0.84, 0), (1.54, 1.15, 0.45), paint_brick),        # above the opening
        ((0.56, 0, 0), (1.54, 0.84, 0.03), plain((96, 48, 36))),   # soot behind the fire
        ((0.40, 1.25, 0), (1.70, ROOM_HEIGHT, 0.28), paint_brick), # chimney
        ((0.14, 1.15, 0), (1.96, 1.26, 0.60), mantel),             # mantel shelf
        ((0.10, 0, 0), (2.00, 0.07, 0.90), plain((150, 136, 126))),# stone hearth
        ((0.72, 0.07, 0.12), (1.38, 0.17, 0.26), dark),            # logs
        ((0.80, 0.17, 0.16), (1.28, 0.25, 0.27), dark),
        ((0.30, 1.26, 0.25), (0.37, 1.47, 0.33), plain(CREAM)),    # candles
        ((0.44, 1.26, 0.28), (0.51, 1.40, 0.36), plain(CREAM)),
        ((1.72, 1.26, 0.25), (1.79, 1.50, 0.33), plain(CREAM)),
    ]
    # Window: a glowing pane, then a frame and cross bars in front of it.
    l, r, b, h = window_x - 0.68, window_x + 0.68, 1.45, 2.80
    boxes.append(((l, b, 0), (r, h, 0.02), window_paint(window_x)))
    for lo, hi in [((l - 0.07, b - 0.07), (r + 0.07, b)), ((l - 0.07, h), (r + 0.07, h + 0.07)),
                   ((l - 0.07, b), (l, h)), ((r, b), (r + 0.07, h)),
                   ((window_x - 0.025, b), (window_x + 0.025, h)), ((l, 2.10), (r, 2.15))]:
        boxes.append(((*lo, 0), (*hi, 0.07), wood))
    for z in (1.5, 3.1):                                           # ceiling beams
        boxes.append(((-half_width, ROOM_HEIGHT - 0.2, z),
                      (half_width, ROOM_HEIGHT, z + 0.22), plain(DARK_WOOD)))
    if half_width == WIDE_ROOM[0]:
        add_wide_furniture(boxes, wood, dark)
    return [(np.array(lo, float), np.array(hi, float), paint) for lo, hi, paint in boxes]


def add_wide_furniture(boxes, wood, dark):
    """A bookshelf on the right and an armchair under the window on the left."""
    left, right = 2.42, 3.66
    for x in (left - 0.06, right):                                 # sides
        boxes.append(((x, 0, 0), (x + 0.06, 2.42, 0.34), wood))
    boxes.append(((left, 0, 0), (right, 2.42, 0.04), dark))        # back
    colours = [(196, 66, 62), (70, 124, 170), (222, 176, 88), (86, 146, 104), (170, 110, 170)]
    for shelf in range(5):
        y = 0.08 + 0.58 * shelf
        boxes.append(((left, y - 0.06, 0), (right, y, 0.34), wood))
        x = left + 0.02
        while shelf < 4 and x < right - 0.12:
            tall = 0.28 + 0.17 * float(hash01(x, shelf))
            thick = 0.08 + 0.06 * float(hash01(shelf + 3, x))
            if hash01(x * 3, shelf + 7) > 0.12:                    # leave a few gaps
                boxes.append(((x, y, 0), (min(x + thick, right), y + tall, 0.24),
                              plain(colours[int(x * 41 + shelf) % 5])))
            x += thick + 0.012
    c, cloth, soft = WIDE_ROOM[1], plain((74, 132, 136)), plain((96, 160, 160))
    boxes += [
        ((c - 0.48, 0.12, 0.55), (c + 0.48, 1.22, 0.76), cloth),   # chair back
        ((c - 0.40, 0.12, 0.70), (c + 0.40, 0.50, 1.36), soft),    # seat
        ((c - 0.62, 0.05, 0.55), (c - 0.40, 0.76, 1.42), cloth),   # arms
        ((c + 0.40, 0.05, 0.55), (c + 0.62, 0.76, 1.42), cloth),
        ((c - 0.24, 0.52, 0.78), (c + 0.20, 0.92, 0.92), plain(RED)),  # cushion
    ]


def trace(origin, rays, boxes, half_width):
    """For every ray find the nearest surface. Returns depth, normal, paint index."""
    n = len(rays)
    depth, normal, paint = np.full(n, 99.0), np.zeros((n, 3)), np.zeros(n, int)
    # The room itself: (axis, position, direction it faces, paint index)
    for axis, value, facing, index in ((1, 0, 1, 0), (1, ROOM_HEIGHT, -1, 1), (2, 0, 1, 2),
                                       (0, -half_width, 1, 2), (0, half_width, -1, 2)):
        d = (value - origin[axis]) / rays[:, axis]
        hit = (d > 0) & (d < depth)
        depth[hit], paint[hit], normal[hit] = d[hit], index, 0
        normal[hit, axis] = facing
    # Boxes: a ray is inside a box while it is between all three pairs of sides.
    inverse = 1 / rays
    for i, (low, high, _) in enumerate(boxes):
        a, b = (low - origin) * inverse, (high - origin) * inverse
        near, far = np.minimum(a, b), np.maximum(a, b)
        enter = near.max(1)
        hit = (enter < far.min(1)) & (enter > 0) & (enter < depth)
        if hit.any():
            axis = near[hit].argmax(1)
            depth[hit], paint[hit] = enter[hit], i + 3
            side = np.zeros((hit.sum(), 3))
            side[np.arange(len(axis)), axis] = -np.sign(rays[hit, axis])
            normal[hit] = side
    return depth, normal, paint


# ================================================================ 2. POINTS
class Points:
    """Collects groups of points. Entry i of every array describes point i."""

    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self.parts = []

    def add(self, pos, normal, colour, start=0.0, glow=0.0, texture=1.0, ambient=0.0,
            fly=0.0, drop=0.0, spin=0.0, breathe=0.0, flick=0.0, lamp=0.0,
            flatten=0.0):
        """start: when it appears.   glow: 1 = gives off light.   ambient: extra base light.
        fly: spirals in.   drop: falls in.   spin: turns with the tree.
        breathe / flick: cat movement.   lamp: 1 = dark until the lights turn on.
        flatten: vertical shift used when characters are too big to show a curve."""
        n = len(pos)
        fill = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
        self.parts.append(dict(
            pos=np.array(pos, float), normal=np.broadcast_to(np.asarray(normal, float), (n, 3)),
            colour=np.broadcast_to(np.asarray(colour, float), (n, 3)), start=fill(start),
            glow=fill(glow), texture=fill(texture), ambient=fill(ambient), fly=fill(fly),
            drop=fill(drop), spin=fill(spin), breathe=fill(breathe), flick=fill(flick),
            lamp=fill(lamp), flatten=fill(flatten), phase=self.rng.uniform(0, 2 * math.pi, n)))

    def ellipsoid(self, n, centre, radii):
        d = unit(self.rng.normal(size=(n, 3)))
        return np.array(centre) + d * radii, unit(d / np.array(radii))

    def tube(self, n, curve, radius):
        """Points on a tube that follows a curve, given as an array of centres."""
        d = unit(self.rng.normal(size=(n, 3)))
        i = np.sort(self.rng.integers(0, len(curve), n))
        return curve[i] + d * np.broadcast_to(radius, len(curve))[i][:, None], d, i / len(curve)

    def finish(self):
        joined = {k: np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}
        order = self.rng.permutation(len(joined["pos"]))   # so any first part is a fair sample
        return {k: v[order] for k, v in joined.items()}


def tree_radius(v):
    """v = 0 at the bottom of the tree, 1 at the tip."""
    return 0.76 * (1 - v) + 0.03


def add_tree(points):
    rng = points.rng
    height = TREE_TOP - TREE_LOW

    # Branches: a cone whose radius jumps back out at every tier.
    n = 60000
    v = 1 - np.sqrt(rng.random(n))
    angle = rng.uniform(0, 2 * math.pi, n)
    tier = np.floor(v * TIERS)
    up = v * TIERS - tier
    r = tree_radius(tier / TIERS) * (1 - 0.55 * up) * rng.uniform(0.92, 1.0, n)
    r *= 1 + 0.07 * np.sin(angle * 11 + tier * 2.1) * (1 - up)
    y = TREE_LOW + v * height - 0.045 * (1 - up)
    around = np.stack([np.cos(angle), np.zeros(n), np.sin(angle)], 1)
    pos = TREE + around * r[:, None] + np.stack([0 * y, y, 0 * y], 1)
    frost = ((up < 0.15) & (rng.random(n) < 0.45))[:, None]
    points.add(pos, unit(around + (0, 0.3, 0)), np.where(frost, FROST, GREEN),
               start=TREE_AT + v * 2.6 + rng.uniform(0, 0.6, n),
               texture=(1.25 - 0.90 * up) * rng.uniform(0.75, 1.15, n),
               ambient=0.27, fly=rng.random(n) < 0.22, spin=1)

    # Trunk
    pos, normal, _ = points.tube(1500, TREE + np.linspace((0, 0, 0), (0, 0.5, 0), 30), 0.09)
    points.add(pos, normal, DARK_WOOD, start=TREE_AT - 0.4, ambient=0.2)

    # Gold garland along a spiral, with coloured bulbs.
    def spiral(s):
        a, v0 = 2 * math.pi * 5 * s, 0.04 + 0.88 * s
        out = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        centre = TREE + out * (tree_radius(v0) + 0.01)[:, None]
        centre[:, 1] += TREE_LOW + v0 * height
        return centre, out, LIGHTS_AT - 0.6 + 2.0 * s

    pos, normal, start = spiral(1 - np.sqrt(rng.random(6000)))
    points.add(pos + rng.normal(0, 0.007, pos.shape), normal, (255, 190, 70), start=start,
               texture=1.4, ambient=0.35, spin=1)
    pos, normal, start = spiral(1 - np.sqrt(np.linspace(1, 0.01, 64)))
    for i in range(64):
        points.add(pos[i] + normal[i] * 0.03 + rng.normal(0, 0.011, (26, 3)), normal[i],
                   BULBS[i % len(BULBS)], start=start[i] + 0.1, glow=1, spin=1)

    # Round ornaments, spread out with the golden angle.
    for i in range(18):
        level = math.floor((0.05 + 0.80 * i / 17) * TIERS)
        a, v0 = i * 2.39996, (level + 0.12) / TIERS
        r0 = tree_radius(level / TIERS)
        centre = TREE + (r0 * math.cos(a), TREE_LOW + v0 * height - 0.06, r0 * math.sin(a))
        pos, normal = points.ellipsoid(500, centre, [0.066 - 0.024 * v0] * 3)
        points.add(pos, normal, BULBS[(i * 3) % len(BULBS)], start=LIGHTS_AT + 0.6 + 0.09 * i,
                   ambient=0.35, texture=1.2, drop=1, spin=1)

    # Star: fill a square with points, keep the ones inside a five-pointed star.
    p = rng.uniform(-1, 1, (14000, 2))
    fifth = 2 * math.pi / 5
    a = np.abs((np.arctan2(p[:, 0], p[:, 1]) + fifth / 2) % fifth - fifth / 2)
    d = np.hypot(p[:, 0], p[:, 1])
    x, y = d * np.cos(a), d * np.sin(a)
    corner = 0.42 * np.array([math.cos(fifth / 2), math.sin(fifth / 2)])
    p = p[(corner[0] - 1) * y - corner[1] * (x - 1) > 0]
    pos = TREE + np.stack([p[:, 0] * 0.19, TREE_TOP + 0.10 + p[:, 1] * 0.19, 0 * p[:, 0]], 1)
    points.add(pos, (0, 0, 1), GOLD, start=STAR_AT, glow=1, drop=0.4)

    # Gifts: six-sided boxes with a ribbon cross.
    places = [(-1.32, 1.80, 0.17, 0.15), (-0.92, 2.15, 0.18, 0.13), (-0.52, 1.75, 0.13, 0.18)]
    for i, ((paper, ribbon), (x, z, half, tall)) in enumerate(zip(GIFTS, places)):
        for axis in range(3):
            for sign in (-1, 1):
                p = rng.uniform(-1, 1, (2200, 3))
                p[:, axis] = sign
                normal = np.zeros(3)
                normal[axis] = sign
                other = [k for k in (0, 2) if k != axis]
                ribboned = np.any(np.abs(p[:, other]) < 0.2, axis=1)[:, None]
                points.add(np.array([x, tall, z]) + p * [half, tall, half], normal,
                           np.where(ribboned, ribbon, paper), start=GIFTS_AT + 0.3 * i,
                           ambient=0.28, drop=1)


def add_cat(points):
    """Built from ellipsoids like clay: body, hip, head, ears, paws, tail."""
    r, rng, size = np.array, points.rng, 1.36
    head, head_size = r((-0.36, 0.165, 0.20)), r((0.165, 0.130, 0.130))

    def place(p):
        return CAT_POS + np.asarray(p) * size

    def add(p, normal, colour, ambient=0.50, shadow=True, **kw):
        # Darken fur just behind the head so the head stands out from the body.
        near_head = np.linalg.norm((p - place(head + (0.03, 0, -0.04))) / size, axis=1)
        texture = 1 - 0.75 * np.exp(-(near_head / 0.20) ** 4) * shadow
        points.add(p, normal, colour, ambient=ambient, texture=texture, **kw)

    # Body and hip, with tabby stripes over the back
    for n, centre, radii in ((18000, (0.02, 0.15, 0), (0.36, 0.17, 0.24)),
                             (14000, (0.20, 0.16, 0.04), (0.22, 0.185, 0.23))):
        p, normal = points.ellipsoid(n, place(centre), r(radii) * size)
        local = (p - CAT_POS) / size
        band = np.sin(local[:, 0] * 40 + np.cos(local[:, 2] * 9) * 1.3) > 0.35
        dark = (band & (normal[:, 1] > 0.10))[:, None]
        add(p, normal, np.where(dark, CAT_STRIPE, CAT), breathe=1)

    # Head, facing the viewer
    p, normal = points.ellipsoid(8000, place(head), head_size * size)
    local = (p - place(head)) / size
    x, y = np.abs(local[:, 0]), local[:, 1]
    marks = (y > 0.060) & (np.abs(x - 0.035) < 0.012)
    add(p, normal, np.where(marks[:, None], CAT_STRIPE, CAT), ambient=0.62, shadow=False)
    for side in (-1, 1):
        # Ear: a cone with a pink inside
        k, a = 1 - np.sqrt(rng.random(2600)), rng.uniform(0, 2 * math.pi, 2600)
        out = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        p = (head + (side * 0.098, 0.085, 0) + out * (0.062 * (1 - k))[:, None]
             + r((side * 0.030, 0.135, 0)) * k[:, None])
        inner = ((out[:, 2] > 0.70) & (k < 0.50))[:, None]
        add(place(p), unit(out + (0, 0.4, 0)), np.where(inner, (240, 140, 150), CAT_STRIPE),
            ambient=0.62, shadow=False)
        # Closed eye: a small curve, like the letter u
        c = np.linspace(-1, 1, 400)
        eye = np.stack([side * 0.074 + c * 0.036, 0.034 - 0.040 * (1 - c * c), 0 * c + 0.14], 1)
        eye[:, 1] += rng.uniform(-0.003, 0.003, 400)
        add(place(head + eye), (0, 0, 1), (96, 78, 104), ambient=0.35, shadow=False,
            flatten=(head[1] + 0.012 - (head + eye)[:, 1]) * size)
    # Muzzle and nose
    p, normal = points.ellipsoid(2000, place(head + (0, -0.052, 0.100)), r((0.070, 0.042, 0.045)) * size)
    add(p, normal, CAT_LIGHT, ambient=0.70, shadow=False)
    p, normal = points.ellipsoid(400, place(head + (0, -0.030, 0.155)), r((0.017, 0.010, 0.010)) * size)
    add(p, normal, (255, 110, 130), ambient=0.9, shadow=False)

    # Front paws under the chin, then a tail that wraps around the body
    for x in (-0.42, -0.24):
        p, normal = points.ellipsoid(1800, place((x, 0.034, 0.33)), r((0.080, 0.034, 0.055)) * size)
        add(p, normal, CAT_LIGHT, ambient=0.55, shadow=False)
    a = np.linspace(-0.25, 1.75, 110)
    curve = np.stack([0.06 + 0.38 * np.cos(a), np.full(110, 0.052), 0.05 + 0.30 * np.sin(a)], 1)
    p, normal, along = points.tube(7000, place(curve), np.linspace(0.060, 0.046, 110) * size)
    rings = np.where((np.sin(along * 38) > 0.2)[:, None], CAT_STRIPE, CAT)
    add(p, normal, np.where(along[:, None] > 0.90, CAT_LIGHT, rings), ambient=0.58, shadow=False,
        flick=np.clip(along - 0.7, 0, 1) * 3.0)


def add_decorations(points, half_width):
    rng = points.rng
    # Wreath on the chimney
    a = np.linspace(0, 2 * math.pi, 200)
    ring = np.stack([1.05 + 0.27 * np.cos(a), 2.02 + 0.27 * np.sin(a), np.full(200, 0.36)], 1)
    p, normal, _ = points.tube(6000, ring, 0.075)
    points.add(p + rng.normal(0, 0.008, p.shape), normal, GREEN, ambient=0.25,
               texture=rng.uniform(0.6, 1.2, len(p)))
    for i in range(12):
        points.add(ring[i * 16] + (0, 0, 0.08) + rng.normal(0, 0.010, (30, 3)), (0, 0, 1),
                   BULBS[i % 5], glow=1, lamp=1)
    for side in (-1, 1):
        points.add(*points.ellipsoid(500, (1.05 + side * 0.075, 1.74, 0.46), (0.075, 0.05, 0.03)),
                   RED, ambient=0.35)

    # Green garland draped along the mantel, with lights
    x = np.linspace(0.16, 1.94, 240)
    drape = np.stack([x, 1.20 - 0.07 * np.abs(np.sin((x - 0.16) * 5.3)), np.full(240, 0.62)], 1)
    p, normal, _ = points.tube(5000, drape, 0.045)
    points.add(p, normal, GREEN, ambient=0.22, texture=rng.uniform(0.6, 1.2, len(p)))
    for i in range(15):
        points.add(drape[8 + i * 16] + (0, 0, 0.05) + rng.normal(0, 0.010, (30, 3)), (0, 0, 1),
                   BULBS[i % 5], glow=1, lamp=1)

    # Stockings: a leg, a foot and a white cuff
    for x0, colour in ((0.42, RED), (1.05, (60, 140, 90)), (1.67, RED)):
        q = rng.uniform((-0.10, -0.42), (0.20, 0.0), (5000, 2))
        leg = (np.abs(q[:, 0]) < 0.07) & (q[:, 1] > -0.33)
        foot = ((q[:, 0] - 0.045) / 0.115) ** 2 + ((q[:, 1] + 0.32) / 0.075) ** 2 < 1
        q = q[leg | foot]
        cuff = (q[:, 1] > -0.09)[:, None]
        pos = np.stack([x0 + q[:, 0], 1.13 + q[:, 1], np.full(len(q), 0.68)], 1)
        points.add(pos, (0, 0, 1), np.where(cuff, (246, 240, 232), colour), ambient=0.35)

    # Candle flames
    for x, y, z in ((0.335, 1.51, 0.29), (0.475, 1.44, 0.32), (1.755, 1.54, 0.29)):
        points.add(rng.normal((x, y, z), (0.010, 0.022, 0.01), (90, 3)), (0, 0, 1),
                   (255, 214, 120), glow=1)

    # String lights across the top of the wall
    x = np.linspace(0.05 - half_width, half_width - 0.05, int(half_width * 300))
    wire = np.stack([x, 3.02 - 0.20 * np.abs(np.sin((x + 2.3) * 2.73)), 0 * x + 0.40], 1)
    points.add(wire, (0, 0, 1), (90, 110, 80), ambient=0.5)
    for i, centre in enumerate(wire[10::20]):
        points.add(centre - (0, 0.045, 0) + rng.normal(0, 0.014, (36, 3)), (0, 0, 1),
                   BULBS[i % 5], glow=1, lamp=1)


def sleepy_z(t):
    """Three letters Z that drift up from the cat, one after another."""
    line = np.linspace(0, 1, 26)
    letter = np.concatenate([np.stack([line, 0 * line + 1], 1), np.stack([line, line], 1),
                             np.stack([line, 0 * line], 1)])
    pos, bright = [], []
    for i in range(3):
        life = (t / 4.2 + i / 3) % 1
        size = 0.07 + 0.09 * life
        x = CAT_POS[0] - 0.30 - 0.30 * life + 0.05 * math.sin(life * 9)
        origin = np.array([x, 0.46 + 0.72 * life, CAT_POS[2] + 0.2])
        pos.append(origin + np.column_stack([letter * size, np.zeros(len(letter))]))
        bright.append(np.full(len(letter), 0.95 * math.sin(math.pi * life) ** 0.7))
    pos, bright = np.concatenate(pos), np.concatenate(bright)
    visible = bright > 0.35                         # a black letter would hide the wall
    return pos[visible], bright[visible]


# ================================================================ 3. LIGHT
def flicker(t):
    """Uneven firelight: three slow waves that never quite line up."""
    warm_up = 0.35 + 0.65 * float(ease_out((t - FIRE_AT) / 2.0))
    return warm_up * (0.88 + 0.07 * math.sin(t * 9.1) + 0.05 * math.sin(t * 14.7 + 1)
                      + 0.05 * math.sin(t * 4.3 + 2))


def lights_on(t):
    return float(np.clip((t - LIGHTS_AT) / 1.8, 0, 1))


def light_layers(p, normal):
    """Coloured light at each position, split by source: night, fire, tree."""
    night = np.tile((0.075, 0.080, 0.105), (len(p), 1))                 # faint and blue
    night += np.clip(normal @ (-0.38, 0.48, 0.79), 0, 1)[:, None] * (0.10, 0.09, 0.09)
    layers = [night]
    for source, colour, power, reach in ((FIRE, (1.0, 0.56, 0.24), 1.75, 0.75),
                                         (TREE + (0, 1.3, 0.35), (1.0, 0.80, 0.52), 0.62, 0.60)):
        to_light = source - p
        d2 = (to_light ** 2).sum(1)
        facing = (normal * to_light).sum(1) / np.sqrt(d2 + 1e-6)
        facing = np.clip(facing * 0.75 + 0.25, 0, 1)                    # soft edges
        layers.append((power * facing / (1 + reach * d2))[:, None] * colour)
    return layers


def light_at(p, normal, t):
    night, fire, tree = light_layers(p, normal)
    return night + fire * flicker(t) + tree * lights_on(t)


def paint_fire(shade, colour, origin, rays, depth, t):
    """Flames: noise that scrolls upwards, cut into the shape of a fire."""
    d = (0.30 - origin[2]) / rays[:, 2]                 # where rays cross the fire
    p = origin + rays * d[:, None]
    u, v = (p[:, 0] - 1.05) / 0.42, (p[:, 1] - 0.13) / 0.64
    inside = (d < depth) & (np.abs(u) < 1.1) & (v > -0.1) & (v < 1.1)
    u, v = u[inside], v[inside]
    n = 0.65 * noise(u * 2.6 + 9, v * 2.4 - t * 2.6) + 0.35 * noise(u * 6 + 30, v * 5 - t * 4.6)
    size = 0.35 + 0.65 * float(ease_out((t - FIRE_AT) / 1.8))
    heat = (1 - np.abs(u) ** 2.2) * 1.02 - v * (0.95 / size) + (n - 0.5) * (0.9 + 1.5 * v)
    hot = heat > 0.16
    cells = np.flatnonzero(inside)[hot]
    heat = np.clip(heat[hot], 0, 1)
    shade[cells] = np.clip(0.35 + 0.75 * heat, 0, 1)
    stops = (0.16, 0.42, 0.78, 1.0)
    colour[cells] = np.stack([np.interp(heat, stops, c) for c in
                              ((214, 255, 255, 255), (52, 122, 196, 240), (18, 28, 78, 186))], 1)
    depth[cells] = d[cells]


# ================================================================ 4. SHADE
class Scene:
    def __init__(self, wide=False):
        self.half_width, window_x = WIDE_ROOM if wide else TALL_ROOM
        self.boxes = make_boxes(self.half_width, window_x)
        self.paints = [paint_floor, paint_ceiling, paint_wall] + [b[2] for b in self.boxes]
        points = Points()
        add_tree(points)
        add_cat(points)
        add_decorations(points, self.half_width)
        self.points = points.finish()
        self.cache_key, self.cache = None, None

    def look_at_room(self, origin, rays, t):
        """Slow part of the room. Its result is reused while the camera is still."""
        depth, normal, paint = trace(origin, rays, self.boxes, self.half_width)
        p = origin + rays * depth[:, None]
        surface, moving = np.zeros((len(p), 3)), []
        for i in np.unique(paint):
            cells = np.flatnonzero(paint == i)
            if hasattr(self.paints[i], "moves"):
                moving.append((cells, p[cells], self.paints[i]))
            else:
                colour, texture, _ = self.paints[i](p[cells], t)
                surface[cells] = colour * texture[:, None]
        layers = [surface * layer for layer in light_layers(p, normal)]
        return rays, depth, layers, moving

    def render(self, t, cols, rows, cell_aspect, big_text=None, moving_camera=True, headroom=0,
               light_steps=None):
        """Return a brightness grid (0..1) and a colour grid for time t.
        headroom keeps that many rows free above the room, for the banner.
        light_steps limits how often per second the firelight changes."""
        fire_t = t if light_steps is None else math.floor(t * light_steps) / light_steps
        # Camera: drifts sideways and slowly moves in. All values in metres.
        k = 1 if moving_camera else 0
        origin = np.array([0.30 * math.sin(2 * math.pi * t / SECONDS) * k, 1.85,
                           7.4 + 0.5 * k * (1 - ease_out(t / 9))])
        # Look a little higher in the video, to leave space for the big message.
        target = np.array([0.03, 1.42 if big_text is not None else 1.05, 0.5])
        forward = unit(target - origin)
        right = unit(np.cross(forward, (0, 1, 0)))
        up = np.cross(right, forward)
        # Show an area at least 4.0 wide and 4.15 tall, whatever the screen shape.
        focal = 6.9 * min(cols * cell_aspect / 4.0, (rows - headroom) / 4.15)
        middle = (rows + headroom) / 2

        # --- 1. ROOM: one ray per cell
        key = (cols, rows, cell_aspect, headroom, tuple(origin))
        if key != self.cache_key:
            gx = (np.arange(cols) + 0.5 - cols / 2) * cell_aspect / focal
            gy = (middle - np.arange(rows) - 0.5) / focal
            gx, gy = [g.ravel() for g in np.meshgrid(gx, gy)]
            rays = forward + gx[:, None] * right + gy[:, None] * up
            self.cache_key, self.cache = key, self.look_at_room(origin, rays, t)
        rays, depth, (night, fire, tree), moving = self.cache
        depth = depth.copy()
        lit = night + fire * flicker(fire_t) + tree * lights_on(fire_t)
        for cells, p, paint in moving:
            colour, _, glow = paint(p, t)
            lit[cells] = colour * glow[:, None]
        shade, colour = self.to_shade(lit)
        paint_fire(shade, colour, origin, rays, depth, t)

        # --- 2. POINTS: project onto the same grid
        # Small grids need fewer points, which keeps the terminal version fast.
        share = int(len(self.points["pos"]) * np.clip(focal ** 2 / cell_aspect / 38000, 0.22, 1))
        s = {name: array[:share] for name, array in self.points.items()}
        s = {name: array[s["start"] <= t] for name, array in s.items()}
        p, normal, b, c = self.move_points(s, t, fire_t)
        if focal < 120:
            p[:, 1] += s["flatten"]
        zp, zb = sleepy_z(t)
        p, b = np.concatenate([p, zp]), np.concatenate([b, zb])
        c = np.concatenate([c, np.tile((225, 232, 255), (len(zp), 1))])

        view = p - origin
        distance = view @ forward
        col = np.round(cols / 2 - 0.5 + (view @ right) / distance * focal / cell_aspect).astype(int)
        row = np.round(middle - 0.5 - (view @ up) / distance * focal).astype(int)
        ok = (col >= 0) & (col < cols) & (row >= 0) & (row < rows) & (distance > 0.1)
        ok[:len(normal)] &= (normal * view[:len(normal)]).sum(1) < 0.05    # faces the camera
        cell = row[ok] * cols + col[ok]
        distance, b, c = distance[ok], b[ok], c[ok]
        front = distance < depth[cell]                                     # not behind furniture
        order = np.argsort(-distance[front])                               # far first, near last
        cell, b, c = cell[front][order], b[front][order], c[front][order]
        shade[cell], colour[cell] = b, c

        shade, colour = shade.reshape(rows, cols), colour.reshape(rows, cols, 3)
        # Darker corners pull the eye to the middle.
        x, y = np.linspace(-1, 1, cols)[None, :], np.linspace(-1, 1, rows)[:, None]
        shade = shade * (1 - 0.30 * np.clip((x * x + y * y) / 2, 0, 1))
        if big_text is not None:
            draw_message(shade, colour, t, big_text)
        return shade, colour

    def move_points(self, s, t, fire_t):
        """Animate the points for time t, then work out their light."""
        age = t - s["start"]
        away = 1 - ease_out(age / 0.8)
        p, normal = s["pos"].copy(), s["normal"].copy()
        p[:, 1] += s["drop"] * away * 0.9
        p[:, 1] *= 1 + 0.05 * s["breathe"] * math.sin(2 * math.pi * t / 3.4)
        p[:, 1] += s["flick"] * 0.10 * max(0, math.sin(t * 1.15)) ** 10

        # Turn the tree slowly around its trunk. New needles spiral in.
        turn = s["spin"] * (2 * math.pi * t / 26 + s["fly"] * away * 1.6)
        cos, sin = np.cos(turn), np.sin(turn)
        wide = 1 + s["fly"] * away * 0.8
        x, z = (p[:, 0] - TREE[0]) * wide, (p[:, 2] - TREE[2]) * wide
        spinning = s["spin"] > 0
        p[spinning, 0] = (TREE[0] + x * cos + z * sin)[spinning]
        p[spinning, 2] = (TREE[2] - x * sin + z * cos)[spinning]
        nx, nz = normal[:, 0], normal[:, 2]
        normal = np.stack([nx * cos + nz * sin, normal[:, 1], -nx * sin + nz * cos], 1)

        on = lights_on(t)
        base = s["ambient"] * np.where(spinning, 0.75 + 1.75 * on, 0.75 + 0.35 * on)
        base = base * (0.55 + 0.45 * np.clip(normal @ (-0.38, 0.48, 0.79), 0, 1))
        light = light_at(p, normal, fire_t) + base[:, None] * (1.0, 0.93, 0.84)
        b, c = self.to_shade(s["colour"] * light * s["texture"][:, None])

        glowing = s["glow"] > 0
        twinkle = 0.78 + 0.22 * np.sin(t * 4 + s["phase"])
        power = np.where(s["lamp"] > 0, 0.10 + 0.90 * on, 1.0) * twinkle
        b[glowing], c[glowing] = power[glowing], s["colour"][glowing]
        spark = np.clip(1 - age / 0.45, 0, 1) * s["fly"]                   # gold as it lands
        b = np.clip(b + 0.6 * spark, 0, 1)
        c = c * (1 - spark[:, None]) + np.array(GOLD) * spark[:, None]
        return p, normal, b, c

    @staticmethod
    def to_shade(lit):
        """Split a lit colour into a brightness (picks the character) and a pure hue."""
        peak = lit.max(1)
        return np.clip(peak / 255, 0, 1) ** 0.72, lit * (255 / np.maximum(peak, 1))[:, None]


def draw_message(shade, colour, t, big_text):
    progress = float(np.clip((t - MESSAGE_AT) / 1.3, 0, 1))
    rows, cols = shade.shape
    h, w = big_text.shape
    top, left = int(rows * 0.055), (cols - w) // 2
    text = big_text.copy()
    text[:, int(w * progress):] = 0
    mask = text > 0.45
    shade[top:top + h, left:left + w][mask] = text[mask]
    colour[top:top + h, left:left + w][mask] = GOLD


# ================================================================ output
def load_font(size):
    for name in ("DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc",
                 "LiberationMono-Bold.ttf", "courbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def make_big_text(message, cols, cell_aspect):
    """Draw the message with a normal font, then shrink it to a grid of cells."""
    font = load_font(120)
    lines = message.split()
    width = max(int(font.getlength(line)) for line in lines)
    image = Image.new("L", (width, 112 * len(lines)))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((width / 2, 112 * i + 56), line, font=font, fill=255, anchor="mm")
    w = int(cols * 0.74)
    h = int(w * cell_aspect * image.height / image.width)
    return np.asarray(image.resize((w, h), Image.BOX), float) / 255


# Letters for the terminal banner, 5 rows each, "/" between rows.
LETTERS = {
    "A": ".###./#...#/#####/#...#/#...#", "B": "####./#...#/####./#...#/####.",
    "C": ".####/#..../#..../#..../.####", "D": "####./#...#/#...#/#...#/####.",
    "E": "#####/#..../####./#..../#####", "F": "#####/#..../####./#..../#....",
    "G": ".####/#..../#..##/#...#/.####", "H": "#...#/#...#/#####/#...#/#...#",
    "I": "###/.#./.#./.#./###", "J": "..###/...#./...#./#..#./.##..",
    "K": "#...#/#..#./###../#..#./#...#", "L": "#..../#..../#..../#..../#####",
    "M": "#...#/##.##/#.#.#/#...#/#...#", "N": "#...#/##..#/#.#.#/#..##/#...#",
    "O": ".###./#...#/#...#/#...#/.###.", "P": "####./#...#/####./#..../#....",
    "Q": ".###./#...#/#.#.#/#..#./.##.#", "R": "####./#...#/####./#..#./#...#",
    "S": ".####/#..../.###./....#/####.", "T": "#####/..#../..#../..#../..#..",
    "U": "#...#/#...#/#...#/#...#/.###.", "V": "#...#/#...#/#...#/.#.#./..#..",
    "W": "#...#/#...#/#.#.#/##.##/#...#", "X": "#...#/.#.#./..#../.#.#./#...#",
    "Y": "#...#/.#.#./..#../..#../..#..", "Z": "#####/...#./..#../.#.../#####",
    "0": ".###./#..##/#.#.#/##..#/.###.", "1": ".#./##./.#./.#./###",
    "2": "####./....#/.###./#..../#####", "3": "####./....#/.###./....#/####.",
    "4": "#...#/#...#/#####/....#/....#", "5": "#####/#..../####./....#/####.",
    "6": ".###./#..../####./#...#/.###.", "7": "#####/...#./..#../.#.../.#...",
    "8": ".###./#...#/.###./#...#/.###.", "9": ".###./#...#/.####/....#/.###.",
    "!": "#/#/#/./#", " ": ".../.../.../.../...",
}


def make_banner(message, cols, rows, cell_aspect):
    """Big letters as a grid of 0 and 1, scaled to the screen. None if too narrow."""
    glyphs = [LETTERS.get(ch, LETTERS[" "]).split("/") for ch in message.upper()]
    lines = [".".join(g[i] for g in glyphs) for i in range(5)]
    small = np.array([[ch == "#" for ch in line] for line in lines])
    tall = max(1, round(rows * 0.12 / 5))
    wide = min(int(cols * 0.90 / small.shape[1]), max(1, round(tall / cell_aspect)))
    return small.repeat(tall, 0).repeat(wide, 1) if wide >= 1 else None


def draw_banner(shade, colour, t, banner):
    h, w = banner.shape
    left = (shade.shape[1] - w) // 2
    shown = banner & (np.arange(w) < w * np.clip((t - MESSAGE_AT) / 1.3, 0, 1))
    shine = 0.94 + 0.06 * np.sin(np.arange(w) * 24 / w - t * 3)     # a slow gleam
    shade[1:1 + h, left:left + w][shown] = np.broadcast_to(shine, (h, w))[shown]
    colour[1:1 + h, left:left + w][shown] = GOLD


def terminal_cell_aspect(cols, rows):
    """Ask the terminal for its size in pixels, to get the true shape of a character."""
    try:
        import select
        import termios
        import tty
    except ImportError:                                 # Windows Command Prompt
        return 0.5
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return 0.5
    fd, reply = sys.stdin.fileno(), ""
    before = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        print("\033[14t", end="", flush=True)
        while select.select([fd], [], [], 0.5)[0] and not reply.endswith("t"):
            reply += os.read(fd, 1).decode(errors="ignore")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, before)
    found = re.search(r"\[4;(\d+);(\d+)t", reply)
    if found:
        aspect = (int(found[2]) / cols) / (int(found[1]) / rows)
        if 0.2 < aspect < 1.2:
            return aspect
    return 0.45


def pack_colour(rgb, levels):
    """Round to fewer colours (less data to send) and pack r, g, b into one number.
    The square root keeps more steps in the dark, where the eye notices them."""
    steps = (np.sqrt(np.clip(rgb, 0, 255) / 255) * levels).round() / levels
    return (steps ** 2 * 255).astype(int) @ (65536, 256, 1)


def play_in_terminal(fps, aspect=None):
    os.system("")                                       # enables colour on Windows
    # Separate screen, hidden cursor, bold text (thicker letters).
    print("\033[?1049h\033[?25l\033[1m", end="")
    begin, previous, scenes, size = time.time(), None, {}, None
    try:
        while True:
            frame_start = time.time()
            if shutil.get_terminal_size() != size:      # first frame, or window resized
                size = shutil.get_terminal_size()
                cols, rows = size.columns, size.lines
                shape = aspect or terminal_cell_aspect(cols, rows)
                banner = make_banner(MESSAGE, cols, rows, shape)
                headroom = 2 if banner is None else banner.shape[0] + 1
                wide = cols * shape / (rows - headroom) > 1.7
                scene = scenes[wide] = scenes.get(wide) or Scene(wide)
                previous = np.full((rows, cols), -1)
                print("\033[2J", end="")
            t = (frame_start - begin) % (SECONDS + 14)
            shade, colour = scene.render(t, cols, rows, shape, moving_camera=False,
                                         headroom=headroom, light_steps=4)
            if banner is not None:
                draw_banner(shade, colour, t, banner)
            index = (shade * (len(RAMP) - 1)).round().astype(int)
            index[shade < 0.13] = 0                     # leave the darkest corners calm
            # Fill each cell with its own colour, so there are no black gaps between
            # characters. Bright cells get dark letters, dim cells get bright letters.
            fill = colour * (0.95 * shade[..., None] ** 1.45)
            bright = (fill @ (0.30, 0.59, 0.11) > 118)[..., None]
            ink = np.where(bright, colour * 0.22, colour * (0.45 + 0.55 * shade[..., None]))
            ink, fill = pack_colour(ink, 9), pack_colour(fill, 22)
            code = np.where(index > 0, ink, 0) << 28 | fill << 4 | index
            # Send only the cells that changed. This matters over the internet.
            out, last_ink, last_fill = ["\033[?2026h"], None, None
            for r in np.flatnonzero((code != previous).any(1)).tolist():
                at, changed = -1, np.flatnonzero(code[r] != previous[r])
                for x, value in zip(changed.tolist(), code[r, changed].tolist()):
                    if x != at:
                        out.append(f"\033[{r + 1};{x + 1}H")
                    a, b, ch = value >> 28, value >> 4 & 0xFFFFFF, value & 15
                    if ch and a != last_ink:
                        out.append(f"\033[38;2;{a >> 16};{a >> 8 & 255};{a & 255}m")
                        last_ink = a
                    if b != last_fill:
                        out.append(f"\033[48;2;{b >> 16};{b >> 8 & 255};{b & 255}m")
                        last_fill = b
                    out.append(RAMP[ch])
                    at = x + 1
            previous = code
            if banner is None:                          # narrow window: plain letters
                shown = " ".join(MESSAGE)[:int(max(0, t - MESSAGE_AT) * 24)]
                out.append(f"\033[1;{max(1, (cols - 2 * len(MESSAGE)) // 2)}H"
                           f"\033[38;2;255;206;92m\033[48;2;12;12;12m{shown}")
            out.append("\033[?2026l")
            print("".join(out), end="", flush=True)
            time.sleep(max(0, 1 / fps - (time.time() - frame_start)))
    except KeyboardInterrupt:
        pass
    finally:
        print("\033[?2026l\033[0m\033[?25h\033[?1049l", end="")   # put everything back


class Painter:
    """Turns a character grid into a picture."""

    def __init__(self, width=1080, height=1920, cell_w=7, cell_h=12):
        self.size = (width, height)
        self.cols, self.rows = width // cell_w, height // cell_h
        self.aspect = cell_w / cell_h
        font = load_font(cell_h)
        tiles = []
        for ch in RAMP:                                 # draw each character once
            tile = Image.new("L", (cell_w, cell_h))
            ImageDraw.Draw(tile).text((cell_w / 2, cell_h / 2), ch, font=font,
                                      fill=255, anchor="mm")
            tiles.append(np.asarray(tile))
        self.tiles = np.stack(tiles).astype(np.uint16)

    def paint(self, shade, colour):
        index = (shade * (len(RAMP) - 1)).round().astype(int)
        rgb = np.clip(colour * (0.35 + 0.75 * shade[..., None]), 0, 255).astype(np.uint16)
        cells = self.tiles[index][..., None] * rgb[:, :, None, None, :] // 255
        picture = cells.transpose(0, 2, 1, 3, 4).reshape(
            self.rows * cells.shape[2], self.cols * cells.shape[3], 3).astype(np.uint8)
        image = Image.new("RGB", self.size)
        image.paste(Image.fromarray(picture), ((self.size[0] - picture.shape[1]) // 2, 0))
        # Glow: add a small, blurred copy of the picture on top of itself.
        small = image.resize((self.size[0] // 6, self.size[1] // 6), Image.BOX)
        glow = small.filter(ImageFilter.GaussianBlur(3)).resize(self.size, Image.BILINEAR)
        lit = np.asarray(image).astype(np.uint16) + np.asarray(glow).astype(np.uint16)
        return Image.fromarray(np.minimum(lit + (8, 6, 10), 255).astype(np.uint8))


def find_ffmpeg():
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg was not found. Run: pip install imageio-ffmpeg") from None


def save(scene, path):
    painter = Painter()
    text = make_big_text(MESSAGE, painter.cols, painter.aspect)

    def frame(t):
        return painter.paint(*scene.render(t, painter.cols, painter.rows, painter.aspect, text))

    if path.lower().endswith(".gif"):
        frames = [frame(i / 10).resize((432, 768)) for i in range(SECONDS * 10)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
        return
    width, height = painter.size
    ffmpeg = subprocess.Popen(
        [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-crf", "21", "-preset", "veryfast", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE)
    total = SECONDS * FPS
    for i in range(total):
        ffmpeg.stdin.write(frame(i / FPS).tobytes())
        if i % FPS == 0:
            print(f"frame {i}/{total}", flush=True)
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", metavar="FILE", help="write an .mp4 or .gif file")
    parser.add_argument("--fps", type=float, default=12, help="terminal speed (default 12)")
    parser.add_argument("--aspect", type=float,
                        help="character width / height, if circles look like eggs")
    args = parser.parse_args()
    if args.save and not args.save.lower().endswith((".mp4", ".gif")):
        parser.error("--save needs a file name ending in .mp4 or .gif")
    if args.fps <= 0:
        parser.error("--fps must be more than 0")
    if args.aspect is not None and args.aspect <= 0:
        parser.error("--aspect must be more than 0")
    if args.save:
        save(Scene(), args.save)
        print("saved", args.save)
    else:
        play_in_terminal(args.fps, args.aspect)
