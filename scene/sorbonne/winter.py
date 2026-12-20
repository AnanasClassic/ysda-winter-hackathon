"""Shared Winter contact geometry. Coordinates in metres except profile tables (mm)."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from functools import lru_cache
from .paths import ROOT

PIN_HEIGHT_MM = 10
BORE_RADIUS_MM = 4.65
BORE_DEPTH_MM = 11  # existing judge depth, independent of collision tessellation
# Guide v3 CAD on scarf and all three heads, in the local seat frame.
BORE_TAPER_MM = 7.8
BORE_END_MM = 11.75
BORE_TIP_RADIUS_MM = 0.70
SEAT_MM = {"base": 44, "scarf": 42}
HEADS = ("hat", "pompom", "earmuffs")
# Noël dimensions in metres. Both local frames point up when docked.
CAP = 0.00788
RIM = 0.0066
PIVOT = 0.030
HANGER_EYE_Z = .01175
HANGER_EYE_HEIGHT = .00494
HANGER_HALF_HEIGHT = (HANGER_EYE_Z + HANGER_EYE_HEIGHT/2)/2
HANGER_RADIUS = .009
BOUGH_HALF_WIDTH = .004
COVER_MM = 0.44
DIAMETERS = tuple(range(45, 96, 5))
# Provisional force for a pair of bare 8x2 mm discs. Not a measured rating.
PULL = 3.35
# Estimate from the Crown reconstruction. Not a guaranteed pose of the star.
CROWN_HEIGHT = 0.510
TOPPER_RADIUS = 0.021
TOPPER_DEPTH = 0.055  # open bell in topper_solids
STAR_MAX_TILT_DEG = 20
STAR_CENTER = 0.108
STAR_WIDTH = 0.150
STAR_HEIGHT = 0.201


def star_outline():
    # In the vertical XZ plane. A gently elongated star with a recessed waist.
    a = np.arange(10) * np.pi / 5
    r = np.where(np.arange(10) % 2, 0.44, 1.0)
    return np.column_stack([0.5 * STAR_WIDTH / np.sin(np.pi / 2.5) * r * np.sin(a),
                            STAR_CENTER + (STAR_HEIGHT - STAR_CENTER) * r * np.cos(a)])


@lru_cache(None)
def topper_solids():
    # Split the shell into convex wedges to leave the underside open.
    depth = TOPPER_DEPTH * 1000
    gs = list(annuli([(16, 0), (TOPPER_RADIUS*1000, 0), (12, depth), (8, depth)], 16))
    gs.append(lathe([(12, depth), (11, 59), (6, 62), (6, 74)], 16))
    # Flat ends of the central jewel create finite opposing contact patches.
    gs.append(dict(lathe([(8.7, -15), (11.5, -12), (11.5, 12), (8.7, 15)], 16),
                   p=[0, 0, STAR_CENTER], q=R.from_euler("x", np.pi/2).as_quat()))
    contour = star_outline()
    for i in range(0, 10, 2):
        pts = []
        for j in (i - 1, i, i + 1):
            x, z = contour[j]
            for sign in (-1, 1):
                pts.append([x, sign * (0.002 if j == i else 0.005), z])
        for sign in (-1, 1):
            pts.append([0, sign * 0.011, STAR_CENTER])
        gs.append(hull(pts))
    return gs


def v3(x, y, z):
    return np.array([x, y, z], float)


def axis(a, b):
    z = b - a
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def box(a, b, r):
    a, b = np.array(a), np.array(b)
    return dict(
        type="box",
        size=[r * 2, r * 2, np.linalg.norm(a - b)],
        q=R.from_matrix(axis(a, b)).as_quat(),
        p=(a + b) / 2,
    )


def hull(v):
    v = np.asarray(v)
    h = ConvexHull(v)
    f = h.simplices.copy()
    a, b, c = v[f].transpose(1, 0, 2)
    rev = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    f[rev] = f[rev, ::-1]
    good, ix = np.unique(f, return_inverse=True)
    return dict(vertices=v[good], faces=ix.reshape(-1, 3))


def lathe(profile, n=24):
    a = np.arange(n) * 2 * np.pi / n
    return hull(
        [
            [r * np.cos(t) * 0.001, r * np.sin(t) * 0.001, z * 0.001]
            for r, z in profile
            for t in a
        ]
    )


def annuli(profile, n=20):
    # Individual convex sectors leave the bore open for insertion.
    for j in range(n):
        yield hull(
            [
                [r * np.cos(t) * 0.001, r * np.sin(t) * 0.001, z * 0.001]
                for r, z in profile
                for t in (j * 2 * np.pi / n, (j + 1) * 2 * np.pi / n)
            ]
        )


@lru_cache(None)
def snow(form):
    with np.load(ROOT / "winter" / (form + ".npz")) as f:
        return f["v"].astype(float), f["f"]


@lru_cache(None)
def snow_geo(form):
    gs = []
    if form == "base":
        gs.append(
            lathe(
                [(29.3, 0), (31.5, 3.6), (35.8, 11), (38, 24), (36.8, 33), (32.1, 44)],
                32,
            )
        )
    else:
        r, h, outer = (15.5, 7, 25.7) if form == "scarf" else (12, 6, 20.3)
        gs += list(
            annuli(
                [
                    (6.15, 0),
                    (r - 0.28, 0),
                    (r + h - 1, h - 1),
                    (outer, BORE_END_MM),
                    (BORE_RADIUS_MM, BORE_END_MM),
                    (BORE_RADIUS_MM, 1.5),
                ]
            )
        )
        # A separate convex sector for the taper keeps the cylindrical
        # entrance open. A single hull would cut diagonally across the bore.
        gs += list(annuli([(BORE_RADIUS_MM, BORE_TAPER_MM),
                           (BORE_RADIUS_MM, BORE_END_MM),
                           (BORE_TIP_RADIUS_MM, BORE_END_MM)]))
        if form == "scarf":
            gs += [lathe([(25.7, BORE_END_MM), (28, 18), (29, 25.5), (28, 33), (25, 42)], 32)]
            for x in (-0.029, 0.029):
                gs.append(dict(type="sphere", p=[x, -0.004, 0.026], size=0.0086))
        else:
            gs += [
                lathe([(20.3, BORE_END_MM), (22, 19.4), (21.4, 25), (18, 32), (10, 38)], 32),
                box(v3(0, -0.020, 0.019), v3(0.002, -0.033, 0.022), 0.0025),
            ]
            if form == "earmuffs":
                for x in (-0.022, 0.022):
                    gs.append(dict(type="sphere", size=0.0065, p=[x, 0, 0.021]))
                gs.append(lathe([(21, 25), (14, 37), (5, 42.8)]))
            else:
                # Detail above the face from the actual Guide v3 hat.
                p = snow(form)[0]
                from scipy.spatial import ConvexHull

                for lo, hi in [(26, 34), (33, 65)]:
                    a = p[(p[:, 2] >= lo * 0.001) & (p[:, 2] <= hi * 0.001)]
                    if len(a) > 4:
                        u = R.random(54, random_state=27).as_matrix()[:, :, 2]
                        gs.append(hull(a[np.unique((a @ u.T).argmax(0))]))
    if form not in HEADS:
        z = SEAT_MM[form]
        r, h = (15.5, 7) if form == "base" else (12, 6)
        gs.append(
            lathe([(4, z - 0.1), (4, z + 6.8), (1.7, z + 9.8), (1.3, z + PIN_HEIGHT_MM)], 20)
        )
        gs += list(
            annuli(
                [
                    (r + 0.55, z),
                    (32.1 if form == "base" else 25, z),
                    (26.5 if form == "base" else 22, z + h),
                    (r + h + 1.4, z + h),
                    (r + h - 0.45, z + h - 1),
                ],
                28,
            )
        )
    return gs


def sockets(s):
    return np.asarray(s["winter"]["sockets"])


def leader_root(s):
    """The last exposed branch extends above the central trunk."""
    return s["size"][2] - TOPPER_DEPTH


def leader_profile(s):
    """Effective tapered envelope of the upright twig. Both renderers and
    physics use these radii and heights in metres. No shelf or latch."""
    tip = s["size"][2]
    return [(.013, leader_root(s)), (.008, tip-.005), (.005, tip)]


def boughs(s):
    """Secondary boughs share the same centerlines in both engines.
    Their geometry is independent of which branches carry a cup."""
    rng = np.random.default_rng(405)
    # Reserve the initial volume of each possible hanging cup, including its
    # rigid eye. Shorten crossing wires at their first intersection. Positions
    # of unoccupied sites are retained so selection cannot change the tree.
    centres = np.asarray(s["winter"].get("hanger_centres", []))
    wire_radius = BOUGH_HALF_WIDTH * np.sqrt(2.)
    clearance = wire_radius + np.hypot(HANGER_RADIUS, HANGER_HALF_HEIGHT)
    # Full whorls on the same three tiers as the main limbs, then the crown.
    # Keep every wire and every needle, including the ones behind ornaments.
    for i, (z, r, n, lift) in enumerate([
        (.094, .181, 10, .045), (.107, .225, 13, .040),
        (.242, .202, 12, .058), (.259, .188, 11, .049),
        (.260, .177, 11, .033), (.396, .145, 9, .061),
        (.406, .118, 8, .040), (.455, .099, 7, .055),
        (.49, .077, 6, .060),
    ]):
        for j in range(n):
            a = 2 * np.pi * (j + i * 0.43) / n + rng.uniform(-0.075, 0.075)
            root = v3(0, 0, z + rng.uniform(-0.009, 0.009))
            tip = root + v3(
                r * np.cos(a), r * np.sin(a), lift * rng.uniform(.85, 1.15)
            ) * rng.uniform(0.86, 1.04)
            # Leave the central twig exposed. A diagonal wire emerging
            # just below its root can still intersect the star's open bell.
            radial = np.linalg.norm(tip[:2])
            t = min(1., (TOPPER_RADIUS+wire_radius)/radial)
            if root[2] + t*(tip[2]-root[2]) + wire_radius > leader_root(s):
                continue
            if centres.size:
                direction = tip-root
                length = np.linalg.norm(direction)
                direction /= length
                offsets = centres-root
                projection = offsets @ direction
                radial2 = (offsets*offsets).sum(1) - projection**2
                hit = (projection > 0) & (radial2 < clearance**2)
                if hit.any():
                    entry = projection[hit] - np.sqrt(clearance**2-radial2[hit])
                    tip = root + direction*min(length, entry.min())
            yield root, tip


def solids(s):
    f = s["form"]
    if f == "fir":
        yield lathe([(59, 0), (74, 23), (61, 71), (32, 88)])
        yield box(v3(0, 0, 0.07), v3(0, 0, leader_root(s)), 0.010)
        for a, b in s["winter"]["branches"]:
            yield box(a, b, 0.009)
        for a, b in boughs(s):
            yield box(a, b, BOUGH_HALF_WIDTH)
    elif f == "leader":
        yield lathe([(1000*r, 1000*z) for r, z in leader_profile(s)])
    elif f == "hanger":
        # Exterior of A1 + Ring + A2. The thread is enclosed in use.
        r = 1000*HANGER_RADIUS
        yield lathe([(8.08, 0), (r, .92), (r, 4.28), (8.08, 5.2),
                     (7.5, 8.44), (6.66, 9.28)], 24)
        yield dict(type="box", p=[0, 0, HANGER_EYE_Z], size=[.00636, .00264, HANGER_EYE_HEIGHT])
    elif f == "ornament":
        r = s["size"][0] / 2
        yield dict(type="sphere", size=r)
        yield dict(lathe([(6.6, -1), (6.6, 7.56), (6.28, 7.88)], 24), p=[0, 0, r])
    else:
        if f == "topper":
            yield from topper_solids()
        else:
            yield from snow_geo(f)


def inertia(s):
    f, m = s["form"], s["mass"]
    if f == "hanger":
        return v3(0, 0, .0042), m * np.array([.000024, .000024, .000031]), np.eye(3)
    if f == "ornament":
        r = s["size"][0] / 2
        # The lower cup and disc shift the COM towards the local +Z pole.
        return (
            v3(0, 0, s["winter"].get("offset", 0)),
            np.full(3, 0.62 * m * r * r),
            np.eye(3),
        )
    if f == "topper":
        # Lightweight hollow plastic with the battery pack omitted.
        return v3(0, 0, 0.088), m * np.array([0.00242, 0.00346, 0.00116]), np.eye(3)
    if f in HEADS or f in ("base", "scarf"):
        z = {
            "base": 0.024,
            "scarf": 0.02475,
            "hat": 0.02655,
            "pompom": 0.0251,
            "earmuffs": 0.0198,
        }[f]
        r = {"base": 0.038, "scarf": 0.030}.get(f, 0.023)
        return (
            v3(0, 0, z),
            m * np.array([0.45 * r * r + 0.11 * z * z] * 2 + [0.51 * r * r]),
            np.eye(3),
        )
    return np.zeros(3), None, None


class Field:
    """Finite range approximation. Loads applied at the cap, no pose edits."""

    def __init__(self, specs):
        self.balls = {
            k: (s["size"][0] / 2 + CAP, s["mass"])
            for k, s in specs.items()
            if s.get("form") == "ornament"
        }
        self.hangers = sorted(
            (k for k, s in specs.items() if s.get("form") == "hanger"),
            key=lambda k: specs[k]["winter"]["index"],
        )
        if self.balls:
            self.plastic = specs["fir"]["winter"]["cover_mm"] * .002

    def forces(self, states):
        # Evaluate against the moving faces, including the reaction on each
        # suspended part. No pose snapping or constraints across the magnets.
        if not self.hangers:
            return
        targets = np.array([states[k]["pose"][:3, 3] for k in self.hangers])
        for key, (r, m) in self.balls.items():
            p = states[key]["pose"]
            u = p[:3, 2]
            point = p[:3, 3] + u*r
            delta = targets - point
            d2 = (delta * delta).sum(1)
            i = d2.argmin()
            other = self.hangers[i]
            up = states[other]["pose"][:3, 2]
            a = u @ up
            gap = delta[i] @ up
            # Only facing poles attract in this approximate model. Use
            # the disc radius for smooth decay, not a capture box.
            if a <= 0 or gap + self.plastic < 0:
                continue
            dr = delta[i] - gap*up
            axial = max(0, gap)
            f = PULL * (1 + (axial + self.plastic) / .0025)**-2
            f *= a*a * np.exp(-(dr @ dr) / .005**2) / (1 + (axial / .004)**2)
            if not f:
                continue
            v = states[key]["velocity"]
            w = states[other]["velocity"]
            # Use the same point on the interface for both the force couple
            # and relative slip. Compute the local velocity of each body.
            arm = .5*delta[i]
            point = point + arm
            speed = v[:3] + np.cross(v[3:], u*r + arm) - w[:3] + np.cross(w[3:], arm)
            damp = min(1, f/.65)
            force = f*(up + dr/.007) - damp*.48*speed
            # The eye has much less inertia about the twist axis than about
            # the pivot. Damp tilt separately so spin remains stable at 500 Hz.
            omega = v[3:] - w[3:]
            spin = (omega @ up)*up
            torque = damp*(.014*np.cross(u, up) - .00024*(omega-spin) - .000025*spin)
            yield key, point, force, torque
            yield other, point, -force, -torque
