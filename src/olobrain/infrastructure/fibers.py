"""Illustrative fiber sheets. Control points and spreads are in display coordinates."""
import numpy as np

from olobrain.domain.model import BrainPartId as I
from olobrain.infrastructure.geometry import AnatomicalMesh, Vec3, _curve_points

# Each station pairs a center with a half-span. Corresponding longitudinal
# ridges travel through the same waist but diverge near projection fields.
ARCUATE = (
    (.55, .00, -.26, .02, .065, -.105),
    (.485, .13, -.36, .02, .02, -.065),
    (.455, .30, -.24, .01, .054, -.024),
    (.45, .315, .03, .015, .043, 0),
    (.446, .245, .21, .025, .060, .025),
    (.49, .15, .325, .055, .115, .055),
)
MOTOR = (
    (.335, .62, -.052, .153, -.132, .146),
    (.267, .43, -.034, .076, -.038, .093),
    (.224, .165, -.035, .023, -.006, .044),
    (.197, .044, -.05, .012, 0, .032),
    (.097, -.157, -.09, .028, 0, .014),
    (.061, -.324, -.086, .021, 0, .008),
    (.034, -.526, -.207, .014, 0, .003),
    (.023, -.62, -.244, .012, 0, .005),
    (-.034, -.727, -.309, .008, 0, .004),
)
OPTIC = (
    (.235, -.045, -.161, .01, .016, 0),
    (.302, -.09, .005, .01, .032, -.044),
    (.38, -.074, -.08, .015, .055, -.071),
    (.41, .005, -.33, .015, .07, -.03),
    (.305, .03, -.56, .019, .089, -.01),
    (.107, .054, -.739, .049, .095, -.085),
)
FORNIX = (
    (.195, .002, -.257, .018, .008, 0),
    (.115, .121, -.198, .024, 0, .003),
    (.038, .159, -.012, .018, 0, 0),
    (.023, .094, .138, .012, 0, .01),
    (.026, -.052, .139, .01, 0, .01),
    (.027, -.145, .037, .01, 0, 0),
)
CALLOSAL = (
    (.016, .292, .073, 0, -.019, .224),
    (.116, .328, .073, 0, -.026, .255),
    (.226, .47, .066, 0, -.05, .334),
    (.298, .57, .022, .017, -.105, .392),
)
LONGITUDINAL = (
    (.394, .412, -.414, .065, .080, .054),
    (.409, .406, -.242, .033, .063, .015),
    (.411, .405, .039, .018, .05, 0),
    (.39, .377, .253, .028, .078, .018),
    (.352, .325, .434, .08, .113, -.027),
)
UNCINATE = (
    (.365, -.311, .222, .061, .017, .081),
    (.34, -.19, .134, .031, .02, .032),
    (.321, -.087, .208, .018, .032, .009),
    (.30, -.087, .375, .045, .04, .002),
    (.236, -.171, .529, .109, .025, .038),
)
IFOF = (
    (.243, .051, -.695, .09, .14, .025),
    (.367, .023, -.42, .032, .073, 0),
    (.36, .00, -.19, .012, .041, 0),
    (.334, .007, .086, .015, .032, 0),
    (.305, .074, .32, .026, .067, 0),
    (.245, .117, .635, .092, .155, .044),
)
ANTERIOR = (
    (-.33, -.138, .124, 0, .025, .06),
    (-.19, -.058, .122, 0, .013, .021),
    (0, -.035, .155, 0, .007, .013),
    (.19, -.058, .122, 0, .013, .021),
    (.33, -.138, .124, 0, .025, .06),
)


def centerline(stations, side=1):
    return [Vec3(side*x, y, z) for x, y, z, *_ in stations]


def _sheet(part, name, stations, side, vector, strands, thickness, color):
    """Build adjacent closed fascicles following the changing bundle cross-section."""
    def sample(offset):
        controls = [Vec3(side*p[offset], *p[offset+1:offset+3]) for p in stations]
        return np.array([(v.x, v.y, v.z) for v in _curve_points(controls, 8)])

    centers, span = sample(0), sample(3)
    tangent = np.gradient(centers, axis=0)
    normal = np.cross(tangent, span)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    for i in range(1, len(normal)):
        if normal[i] @ normal[i-1] < 0:
            normal[i] *= -1
    # Parallel fascicles share an overlapping core, then separate toward the ends.
    # Each has an elliptical section and its own curved, tapered terminal profile.
    u = np.linspace(-1, 1, strands)[:, None]
    t = np.linspace(0, 1, len(centers))[None, :]
    flare = (2*t - 1)**4
    drift = .028*np.sin(7*u + 3*t) + .019*np.cos(12*u - 5*t)
    across = u + drift + .015*np.sin(23*u)*flare
    base = centers + span * across[:, :, None]
    extension = 2.15*(1 - u*u) + .84*np.sin(17*u) + .65*np.sin(31*u) + .55*np.sin(9*u)
    base += tangent * (extension*(2*t-1)**5)[:, :, None]
    lift = .4*np.sin(7*u + 3*t) + .33*np.cos(12*u - 8*t) + .14*np.sin(30*u)
    base += normal * (lift*thickness*(.40 + flare))[:, :, None]
    width = (1.58 - .77*flare)/strands
    height = thickness * (.13 + .87*np.sin(np.pi*t)**.52) * np.sqrt(1.06 - u*u)
    angles = np.arange(8)*np.pi/4
    grid = (base[:, :, None] + (width[:, :, None]*span)[:, :, None]*np.cos(angles)[:, None]
            + (height[:, :, None]*normal)[:, :, None]*np.sin(angles)[:, None])
    idx = np.arange(grid.size//3).reshape(grid.shape[:3])
    a, b = idx[:, :-1], idx[:, 1:]
    c, d = np.roll(a, -1, 2), np.roll(b, -1, 2)
    faces = [np.stack([a, b, c, b, d, c], axis=-1).reshape(-1, 3)]
    for ring in (idx[:, 0], idx[:, -1, ::-1]):
        faces.append(ring[:, [[0, i, i+1] for i in range(1, 7)]].reshape(-1, 3))
    # Smooth much of the shading across the bundle while keeping striations.
    directions = np.cross(tangent, normal)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    shading = (normal[:, None]*np.sin(angles)[:, None]
               - .35*directions[:, None]*np.cos(angles)[:, None])
    shading = np.broadcast_to(shading, grid.shape).reshape(-1, 3)
    grooves = (.17 + .12*np.cos(21*u + 1.5*t))[:, :, None] * np.cos(angles)**2
    return AnatomicalMesh(
        part, tuple(Vec3(*v) for v in grid.reshape(-1, 3).tolist()), tuple(map(tuple, np.vstack(faces).tolist())),
        "#72d7dc", color, Vec3(*vector), default_visible=False, element_key=part.value, element_name=name,
        vertex_normals=tuple(Vec3(*v) for v in shading.tolist()), recess=tuple(grooves.ravel().tolist()),
        view="fibers",
    )


def bundles(names):
    for side, s in (("L", 1), ("R", -1)):
        for key, stations, vector, count, thickness, color in (
            ("ARCUATE_FASCICULUS", ARCUATE, (.72*s, .32, .10), 16, .018, "#f1dcbb"),
            ("SUPERIOR_LONGITUDINAL_FASCICULUS", LONGITUDINAL, (.68*s, .52, .04), 19, .016, "#efe3ca"),
            ("UNCINATE_FASCICULUS", UNCINATE, (.6*s, -.22, .54), 13, .013, "#e0c09c"),
            ("INFERIOR_FRONTO_OCCIPITAL_FASCICULUS", IFOF, (.64*s, -.08, -.16), 17, .014, "#eccea9"),
            ("INTERNAL_CAPSULE_CORTICOSPINAL", MOTOR, (.44*s, .12, -.06), 23, .017, "#f2e1be"),
            ("OPTIC_RADIATION_MEYER_LOOP", OPTIC, (.54*s, -.16, -.50), 14, .013, "#ecd7b6"),
            ("FORNIX", FORNIX, (.22*s, .32, -.04), 6, .009, "#e8d7bc"),
        ):
            part = I[key+"_"+side]
            yield _sheet(part, names[part], stations, s, vector, count, thickness, color)
        part = I.CORPUS_CALLOSUM_BODY
        yield _sheet(part, names[part], CALLOSAL, s, (0, .64, .04), 39, .018, "#e9d1ab")
    part = I.ANTERIOR_COMMISSURE
    yield _sheet(part, names[part], ANTERIOR, 1, (0, .06, .54), 7, .009, "#eedec2")
