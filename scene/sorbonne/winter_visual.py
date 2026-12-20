"""Indexed mesh batches for RTX and the matching Twin foreground."""

from .winter import *
from collections import defaultdict

from .noel import PLASTIC
INK = (0.008, 0.012, 0.026)
WHITE = (0.9, 0.93, 0.96)
BRASS = (0.80, 0.475, 0.138)
CHAMPAGNE = (0.99, 0.795, 0.436)
CRYSTAL = (0.944, 0.935, 0.873)
LAMP = (1.0, 0.81, 0.43)
PINE = [
    (0.027, 0.074, 0.026),
    (0.057, 0.127, 0.041),
    (0.113, 0.186, 0.074),
    (0.011, 0.038, 0.014),
]


def ring(profile, n=24):
    angle = np.arange(n) * 2 * np.pi / n
    v = np.vstack(
        [
            np.stack([r * np.cos(angle), r * np.sin(angle), np.full(n, z)], 1)
            for z, r in profile
        ]
    )
    i = np.arange((len(profile) - 1) * n)
    j = i + 1 - n * ((i + 1) % n == 0)
    f = np.vstack([np.stack([i, j, i + n], 1), np.stack([j, j + n, i + n], 1)])
    return v, f


def sphere(r, n=20):
    return ring(
        [
            (r * np.sin(a), r * np.cos(a))
            for a in np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)
        ],
        n,
    )


NOEL = ROOT / "winter" / "noel"


@lru_cache(None)
def noel(part, radius=None):
    with np.load(NOEL / (part + ".npz")) as data:
        v, f = data['v'], data['f']
    if part == "B2-Seat":
        # Preserve the threaded end and change only the concave glue face.
        rho2 = (v[:, :2]**2).sum(1)
        def sag(r):
            return rho2 / (r + np.sqrt(r*r - rho2))
        v[:, 2] -= np.clip((-v[:, 2] - 7.36)/.52, 0, 1) * (sag(radius*1000) - sag(34.3))
    return v * .001, f


def bauble_uv(f, n=64):
    # Split the UV seam without splitting the corresponding surface normals.
    u = (f % n) / n
    u += (np.ptp(u,axis=1)[:,None] > .5) & (u == 0)
    return np.stack((u, (f // n) * (2/n)),axis=2).astype('f')


def batches(s):
    batches = defaultdict(list)

    def add(col, mesh, p=0, rot=None):
        v, f = mesh
        batches[tuple(col)].append(((v if rot is None else np.einsum("ij,kj->ki", rot, v)) + p, f))

    def stick(a, b, r, c):
        a, b = np.asarray(a), np.asarray(b)
        add(
            c,
            ring(
                [
                    (0, 0),
                    (0, r),
                    (np.linalg.norm(b - a), r * 0.65),
                    (np.linalg.norm(b - a), 0),
                ],
                10,
            ),
            a,
            axis(a, b),
        )

    f = s["form"]
    if f == "topper":
        # Pearly, open bell, matching the tapered bore in topper_solids.
        pearl = (0.96, 0.896, 0.76)
        add(pearl, ring([(0, .016), (0, .021), (.003, .021), (.055, .012),
                         (.059, .011), (.062, .006), (.074, .006), (.074, 0)], 48))
        add(pearl, ring([(.055, 0), (.055, .008), (0, .016)], 48))
        add(BRASS, ring([(.002, .021), (.003, .0213), (.004, .0208)], 48))
        add(BRASS, ring([(.053, .0123), (.056, .0124), (.057, .0118)], 48))
        contour = star_outline()
        center = v3(0, 0, STAR_CENTER)
        ends = np.column_stack((contour[:, 0], np.zeros(10), contour[:, 1]))

        def jewel(pos, rx, ry, rz, color, angle=0):
            # Flat triangular facets and a small table on each end.
            v, triangles = ring([(-1, 0), (-.79, .58), (-.18, 1),
                                 (.18, 1), (.79, .58), (1, 0)], 10)
            v = v[:, [0, 2, 1]] * [rx, ry, rz]
            add(color, (v, triangles[:, ::-1]), pos, R.from_euler("y", angle).as_matrix())

        def braid(a, b, r):
            stick(a, b, r, BRASS)
            for t in np.linspace(0, 1, 1 + int(np.linalg.norm(a-b) / .0034)):
                add(CHAMPAGNE, sphere(r*1.12, 8), a + t*(b-a))

        for j, end in enumerate(ends):
            nxt = ends[(j + 1) % 10]
            braid(end, nxt, .00175)
            for sign in (-1, 1):
                braid(center + [0, sign*.012, 0], end, .00135 if j % 2 else .00195)
            if j % 2:
                continue
            angle = j * np.pi / 5
            d = end - center
            side = v3(np.cos(angle), 0, -np.sin(angle))
            for sign in (-1, 1):
                jewel(center + .255*d + sign*.008*side, .005, .008, .0085,
                      CHAMPAGNE, angle + sign*.36)
                jewel(center + .485*d + sign*.010*side, .0084, .007, .0098,
                      CRYSTAL, angle + sign*.32)
                jewel(center + .685*d + sign*.006*side, .0047, .0045, .007,
                      CHAMPAGNE, angle - sign*.21)
                for t, z in [(.31, .009), (.58, .006)]:
                    add(LAMP, sphere(.0037, 14), center + t*d + [0, sign*z, 0])
        add(CRYSTAL, ring([(-.015, 0), (-.015, .0087), (-.012, .0115),
                           (.012, .0115), (.015, .0087), (.015, 0)], 16),
            center, R.from_euler("x", np.pi/2).as_matrix())
        for sign in (-1, 1):
            for a in np.arange(20) * np.pi / 10:
                add(BRASS, sphere(.0017, 10),
                    center + [.012*np.cos(a), sign*.010, .012*np.sin(a)])
    elif f == "ornament":
        r = s["size"][0] / 2
        spin = R.from_euler('z', s['winter']['phase'] * 2*np.pi).as_matrix()
        add(s["color"], sphere(r, 64), rot=spin)
        for key in ("B1-Ball", "B2-Seat"):
            add(PLASTIC, noel(key, r if key == "B2-Seat" else None), [0, 0, r + CAP])
    elif f == "hanger":
        for key in ("A1-Tree", "A2-Eye", "Ring"):
            add(PLASTIC, noel(key))
        for side in (-.002, .002):
            stick([0, side, .01104], [0, 0, PIVOT], .00065, PLASTIC)
        stick([0, -.002, .01104], [0, .002, .01104], .00065, PLASTIC)
    elif f == "fir":
        rng = np.random.default_rng(903)
        brown = (0.115, 0.046, 0.016)
        # Pleats gather around the cord and open again above the tie.
        cloth = (0.49, 0.266, 0.119)
        twine = (0.32, 0.158, 0.055)
        profile = [
            (0, 0), (0, 0.055), (0.004, 0.063), (0.014, 0.069),
            (0.028, 0.071), (0.044, 0.069), (0.061, 0.059),
            (0.074, 0.045), (0.082, 0.029), (0.085, 0.025),
            (0.091, 0.033), (0.096, 0.049), (0.093, 0.052),
            (0.091, 0.048), (0.087, 0.027), (0.083, 0.011),
        ]
        v, faces = ring(profile, 112)
        theta = np.arctan2(v[:, 1], v[:, 0])
        z = v[:, 2].copy()
        fold = theta + 0.14 * np.sin(23 * z + theta * 3)
        seam = np.maximum(0, np.sin(7 * fold + np.sin(3 * theta))) ** 4
        cuff = np.clip((z - 0.086) / 0.009, 0, 1)
        v[:, :2] *= (1 + 0.04 * np.sin(5 * fold) + 0.036 * np.cos(11 * fold)
                     - 0.21 * seam * np.minimum(1, z / 0.068)
                     + cuff * 0.15 * np.sin(3 * theta))[:, None]
        v[:, 2] += cuff * (0.005 * np.sin(6 * fold) - 0.026 * seam)
        add(cloth, (v, faces))
        for height in [0.082, 0.085]:
            add(twine, ring([(height - 0.002, 0.024), (height, 0.031),
                             (height + 0.002, 0.026)], 48))
        stick(v3(0, 0, 0.075), v3(0, 0, leader_root(s)), 0.012, brown)

        def brush(a, b, radius, density, lift=0.0):
            # Spiral strips along the wire. Bend the outer half up, and fan
            # the last needles into a round cap. The wire stays on the collider.
            frame = axis(a, b)
            length = np.linalg.norm(b - a)
            stick(a, b, 0.004, PINE[3])
            n = int(length * density)
            t = ((np.arange(n) + rng.random(n)) / n)[:, None]
            phase = np.arange(n) * 2.39996323 + rng.uniform(-0.11, 0.11, n)
            d = np.stack([np.cos(phase), np.sin(phase)], 1)
            radial = d[:, :1]*frame[:, 0] + d[:, 1:]*frame[:, 1]
            side = d[:, :1]*frame[:, 1] - d[:, 1:]*frame[:, 0]
            curl = np.maximum(t - 0.18, 0) / 0.82
            root = a + (b - a) * t + [0, 0, lift] * curl**2
            pitch = rng.uniform(0.08, 0.37, (n, 1)) + 1.20 * t**31
            blade = radial * np.cos(pitch) + frame[:, 2] * np.sin(pitch)
            tip = root + blade * radius * rng.uniform(0.86, 1.04, (n, 1))
            width = 0.00138 * (side + rng.uniform(-0.66, 0.66, (n, 1)) * radial)
            v = np.stack((root - width, root + width, tip + width*0.72, tip - width*0.72), 1)
            for c, part in zip(PINE, np.array_split(v[rng.permutation(len(v))], len(PINE))):
                ids = np.arange(len(part))[:, None] * 4
                add(c, (part.reshape(-1, 3), np.vstack((ids + [0,1,2], ids + [2,3,0]))))

        for a, b in s["winter"]["branches"]:
            a, b = np.array(a), np.array(b)
            stick(a, b, 0.008, brown)
            brush(a, b, 0.04 - 0.019*a[2], 9300, rng.uniform(0.021, 0.035))
        for root, tip in boughs(s):
            height = root[2]
            # Short understory on the lowest wires and near the leader.
            if height < 0.11:
                stick(root, tip, 0.004, PINE[3])
                brush(root + 0.46*(tip-root), tip, 0.017, 4100, 0.02)
            elif height > 0.475:
                stick(root, tip, 0.004, PINE[3])
                brush(root, root + (tip-root)*0.91, 0.018, 5200)
            elif 0.19 < height < 0.24 or 0.34 < height < 0.38:
                brush(root, tip, 0.033, 8400, 0.014)
            else:
                brush(root, tip, 0.026, 5400)
        # Upright inner sprays between the three load-bearing tiers.
        for sign in (-1, 1):
            brush(v3(0,0,0.142), v3(sign*0.175,-0.087,0.224), 0.036, 8350, 0.029)
            brush(v3(0,0,0.291), v3(sign*0.119,-0.114,0.387), 0.032, 8100, 0.04)
            for y in (-0.085, 0.070):
                brush(v3(0,0,0.29), v3(sign*0.143,y,0.36), 0.031, 8200, 0.021)
        for j in range(9):
            az = (j + 0.25) * 2*np.pi / 9
            u = v3(np.cos(az), np.sin(az), 0)
            brush(v3(0,0,0.298), u*0.078 + [0,0,0.391], 0.032, 7650)
        brush(v3(0, 0, 0.148), v3(0, 0, leader_root(s)), 0.048, 7900)
    elif f == "leader":
        profile = [(z, r) for r, z in leader_profile(s)]
        add(PINE[3], ring([(profile[0][0], 0), *profile, (profile[-1][0], 0)], 24))
    else:
        v, faces = snow(f)
        x, y, z = v[faces].mean(1).T * 1000
        col = np.zeros(len(x), int)
        if f in HEADS:
            col[(z > 25.7) if f != "earmuffs" else ((abs(x) > 21.8) | (z > 40))] = 1
            col[(y < -17) & (abs(x) < 4.3) & (z > 15) & (z < 23.3)] = 2
            col[
                (y < -17)
                & (abs(x) > 4)
                & (abs(x) < 11)
                & (z > 21.1)
                & (z < 27)
                & (np.hypot(x, y) > 20.85)
            ] = 3
            col[
                (y < -16)
                & (abs(x) < 12)
                & (z > 10)
                & (z < 17)
                & (x * x + y * y + (z - 19.4) ** 2 > 22**2)
            ] = 3
        elif f == "scarf":
            col[
                ((z >= 38) & (np.hypot(x, y) > 20))
                | (abs(x) > 28.9)
                | ((x > 7) & (y < -16) & (np.hypot(x, y) > 29) & (z > 16))
            ] = 1
            col[(abs(x) < 3.5) & (y < -26) & (y * y + (z - 25.5) ** 2 > 29**2)] = 3
        elif f == "base":
            col[(y < -34) & (y * y + x * x + (z - 24) ** 2 > 38.2**2)] = 4
        if not s["winter"].get("colored", False):
            col[:] = 0
        for i, c in enumerate(
            [
                WHITE,
                {
                    "hat": INK,
                    "pompom": (0.73, 0.035, 0.065),
                    "earmuffs": (0.006, 0.23, 0.34),
                }.get(f, (0.67, 0.016, 0.035)),
                (0.95, 0.21, 0.016),
                INK,
                (0.025, 0.29, 0.49),
            ]
        ):
            if (col == i).any():
                add(c, (v, faces[col == i]))
    for c, chunks in batches.items():
        off = 0
        vs = []
        fs = []
        for v, f in chunks:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        yield c, np.vstack(vs).astype("f"), np.vstack(fs).astype("i")


def draw(u, root, s):
    from pxr import UsdGeom as G, UsdShade as S, Gf, Vt
    from .paper import material

    for i, (c, v, f) in enumerate(batches(s)):
        path = root + "/Part" + str(i)
        z = G.Mesh.Define(u, path)
        z.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        z.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
        z.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        z.CreateSubdivisionSchemeAttr("none")
        z.CreateDoubleSidedAttr(True)
        z.CreateDisplayColorAttr([Gf.Vec3f(*map(float, c))])
        texture = None
        if s["form"] == "ornament" and i == 0 and s["winter"]["patterned"]:
            from pxr import Sdf

            texture = str(NOEL / f"{s['winter']['design']:02d}.png")
            uv = bauble_uv(f).reshape(-1, 2)
            G.PrimvarsAPI(z).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            ).Set(Vt.Vec2fArray.FromNumpy(uv))
        paint = material(u, path + "Paint", tuple(map(float, c)), texture)
        if texture:
            shader = S.Shader.Get(u, path + "Paint/Surface")
            shader.GetInput("roughness").Set(.31)
            shader.GetInput("metallic").Set(.15)
        if s["form"] == "topper":
            from pxr import Sdf

            shader = S.Shader.Get(u, path + "Paint/Surface")
            shader.GetInput("roughness").Set(.18 if c in (CRYSTAL, BRASS) else .30)
            shader.GetInput("metallic").Set(.60 if c in (CHAMPAGNE, BRASS) else .08)
            if c == LAMP:
                shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(6.0, 3.4, 1.05)
                )
        S.MaterialBindingAPI.Apply(z.GetPrim()).Bind(paint)


def surface(s):
    import trimesh

    return trimesh.util.concatenate(
        [trimesh.Trimesh(v, f, process=False) for _, v, f in batches(s)]
    )
