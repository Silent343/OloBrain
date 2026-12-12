"""Display geometry derived from fsaverage. See data/FreeSurfer-LICENSE.txt.

The mappings to OloBrain's teaching catalog are approximations, especially
functional subregions, which are not defined by the anatomical labels.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np

from olobrain.domain.model import BrainPartId as I
from olobrain.infrastructure.geometry import AnatomicalMesh, Vec3

DATA = Path(__file__).with_name("data")


def _model(points):
    return points * np.float32(0.011) + np.array([0, 0, 0.16], dtype=np.float32)


def _normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    normals = np.zeros_like(points)
    for column in faces.T:
        np.add.at(normals, column, area)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)


def _mesh(part, name, explosion, colors, points, faces, *, normals=None, recess=None, **kwargs):
    ids, local = np.unique(faces.ravel(), return_inverse=True)
    vertices = points[ids]
    # The desktop renderer reverses the historical clockwise mesh convention.
    triangles = local.reshape(-1, 3)[:, ::-1]
    return AnatomicalMesh(
        part, tuple(Vec3(*p) for p in vertices.tolist()), tuple(map(tuple, triangles.tolist())),
        *colors, explosion, element_key=part.value, element_name=name,
        deformation_center=Vec3(*vertices.mean(axis=0).tolist()),
        vertex_normals=() if normals is None else tuple(Vec3(*p) for p in normals[ids].tolist()),
        recess=() if recess is None else tuple(recess[ids].tolist()), **kwargs,
    )


def _regions(side, labels, centers):
    """Desikan–Killiany label numbers, plus explicit teaching subdivisions."""
    left = side == "L"
    def paired(base):
        return I[base + "_" + side]

    groups = {
        1: paired("SUPERIOR_TEMPORAL_GYRUS"), 2: paired("CINGULATE_GYRUS"),
        3: paired("PREMOTOR_CORTEX_PMA"), 5: paired("CUNEUS"),
        6: paired("PARAHIPPOCAMPAL_ENTORHINAL"), 7: paired("FUSIFORM_GYRUS"),
        8: paired("ANGULAR_GYRUS"), 9: paired("INFERIOR_TEMPORAL_GYRUS"),
        10: paired("CINGULATE_GYRUS"), 11: paired("LATERAL_OCCIPITAL_CORTEX"),
        12: paired("ORBITOFRONTAL_CORTEX"), 13: paired("LINGUAL_GYRUS"),
        14: paired("ORBITOFRONTAL_CORTEX"), 15: paired("MIDDLE_TEMPORAL_GYRUS"),
        16: paired("PARAHIPPOCAMPAL_ENTORHINAL"), 17: paired("PARACENTRAL_LOBULE"),
        18: I.BROCA_PARS_OPERCULARIS_L if left else I.RIGHT_HOMOLOGUE_BROCA_R,
        19: paired("INFERIOR_FRONTAL_PARS_ORBITALIS"),
        20: I.BROCA_PARS_TRIANGULARIS_L if left else I.RIGHT_HOMOLOGUE_BROCA_R,
        21: paired("PRIMARY_VISUAL_CALCARINE_V1"), 22: paired("PRIMARY_SOMATOSENSORY_S1"),
        23: paired("CINGULATE_GYRUS"), 24: paired("PRIMARY_MOTOR_CORTEX_M1"),
        25: paired("PRECUNEUS"), 26: paired("CINGULATE_GYRUS"),
        27: paired("MIDDLE_FRONTAL_GYRUS"), 28: paired("SUPERIOR_FRONTAL_GYRUS"),
        29: paired("SUPERIOR_PARIETAL_LOBULE"), 30: paired("SUPERIOR_TEMPORAL_GYRUS"),
        31: paired("SUPRAMARGINAL_GYRUS"), 32: paired("FRONTAL_POLE"),
        33: paired("MIDDLE_TEMPORAL_GYRUS"), 34: I.PRIMARY_AUDITORY_HESCHL_BI,
        35: paired("INSULAR_CORTEX"),
    }
    # Leave the non-cortical medial wall unassigned. It is not a gyrus.
    x, y, z = centers.T
    labels[(labels == 28) & (abs(x) < .19) & (z < .38) & (y > .43)] = 36
    groups[36] = paired("SUPPLEMENTARY_MOTOR_AREA_SMA")
    labels[(labels == 3) & (z < .31) & (y > .44)] = 37
    groups[37] = paired("FRONTAL_EYE_FIELD_FEF")
    if left:
        labels[(labels == 30) & (z < -.19)] = 38
        labels[labels == 1] = 39
        groups.update({38: I.WERNICKE_AREA_L, 39: I.GESCHWIND_TERRITORY_L})
    for part in dict.fromkeys(groups.values()):
        mask = np.isin(labels, [k for k, v in groups.items() if v == part])
        if mask.any():
            yield part, mask


def _cut_window(points, white, normals, recess, faces):
    """Clip each crossing triangle at the same interpolated edge on both banks."""
    x, y, z = points.T
    distance = ((y-.15)/.50)**2 + ((z-.015)/.73)**2 - 1 - (x/.54)**4
    inside = distance[faces] >= 0
    count = inside.sum(axis=1)
    kept = [faces[count == 3]]
    owners = [np.flatnonzero(count == 3)]
    border, border_owners = [], []
    attributes = np.column_stack([points, white, normals, recess])
    arrays = [attributes]
    index = len(points)
    for n in (1, 2):
        ids = np.flatnonzero(count == n)
        # Rotate indices so the isolated vertex is always first.
        start = np.argmax(inside[ids] == (n == 1), axis=1)
        a, b, c = faces[ids[:, None], (start[:, None] + np.arange(3)) % 3].T
        for other in (b, c):
            w = distance[a] / (distance[a] - distance[other])
            arrays.append(attributes[a] + w[:, None]*(attributes[other]-attributes[a]))
        left = np.arange(index, index+len(ids))
        right = left + len(ids)
        index += 2*len(ids)
        if n == 1:
            kept.append(np.column_stack([a, left, right]))
            owners.append(ids)
            border.append(np.column_stack([left, right]))
        else:
            kept.extend([np.column_stack([left, b, c]), np.column_stack([left, c, right])])
            owners.extend([ids, ids])
            border.append(np.column_stack([right, left]))
        border_owners.append(ids)
    pial, white, normals, recess = np.split(np.vstack(arrays), [3, 6, 9], axis=1)
    return (pial, white, normals, recess.ravel(), np.vstack(kept), np.concatenate(owners),
            np.vstack(border), np.concatenate(border_owners))


def _face_labels(vertex_labels, faces):
    """Use majority vote. Resolve three-way boundaries from neighboring faces."""
    corners = np.sort(vertex_labels[faces], axis=1)
    labels = corners[:, 1].copy()
    tie = (corners[:, 0] != labels) & (corners[:, 2] != labels)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    key = edges.min(1).astype(np.int64) * len(vertex_labels) + edges.max(1)
    pairs = np.argsort(key).reshape(-1, 2)
    adjacent = np.empty(len(key), dtype=np.int32)
    adjacent[pairs] = pairs[:, ::-1] % len(faces)
    neighbors = labels[adjacent.reshape(3, -1).T[tie]]
    # Use only regions actually present at the junction.
    votes = (corners[tie, :, None] == neighbors[:, None, :]).sum(axis=2)
    labels[tie] = corners[tie, np.argmax(votes, axis=1)]
    return labels


def cortex(side, names):
    with np.load(DATA / f"cortex_{side}.npz", allow_pickle=False) as data:
        faces = data["faces"].astype(np.int32)
        labels = _face_labels(data["labels"], faces)
        depth = data["sulc"].astype(np.float32)
        shadow = data["shadow"].astype(np.float32)
        points, white = (_model(data[key][:, [0, 2, 1]] * np.array([-1, 1, 1], 'f'))
                         for key in ("pial", "white"))
    sign = 1 if side == "L" else -1
    hemisphere = "left" if sign > 0 else "right"
    normals = _normals(points, faces)
    centers = points[faces].mean(axis=1)
    recess = np.clip(.22 * (depth + .35) + .99 * shadow, 0, 1)
    ribbon = np.vstack((points, white))
    # Open the camera-facing cortex. Use its own white surface to close the
    # exposed cortical ribbon along every cut edge, including sulcal banks.
    rim, inner, rim_normals, rim_depth, clipped, source, boundary, owner = _cut_window(
        points, white, normals, recess, faces
    )
    layers = np.vstack((rim, inner))
    for part, mask in _regions(side, labels, centers):
        center = centers[mask].mean(0)
        direction = Vec3(*center.tolist()).normalized()
        if part == I.PRIMARY_AUDITORY_HESCHL_BI:
            direction = Vec3(0, .38, -.72)
        palette = ("#379eb5", "#e9b2a0")
        if part.name.startswith(("PRIMARY_", "BROCA", "WERNICKE")):
            palette = ("#25cbdc", "#e9b2a0")
        surface = _mesh(part, names[part], direction, palette, points, faces[mask],
                        normals=normals, recess=recess, view="exterior")
        yield surface
        # Give detached parcels a gray/white interface and side walls. Use
        # identical boundary indices on both surfaces so they move as one.
        patch = faces[mask]
        edges = np.vstack([patch[:, [0, 1]], patch[:, [1, 2]], patch[:, [2, 0]]])
        _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
        a, b = edges[first[counts == 1]].T
        n = len(points)
        sides = np.column_stack((b, a, a+n, b, a+n, b+n)).reshape(-1, 3)
        yield _mesh(part, names[part], direction, ("#8ab4bf", "#e8cbb3"),
                    ribbon, np.vstack((patch[:, ::-1]+n, sides)), tissue=False,
                    view="exterior", default_visible=False)
        yield replace(surface, view=f"cutaway-{hemisphere}-far", realistic_color="#966759",
                      analysis_color="#42687c")
        view = f"cutaway-{hemisphere}-near"
        region = mask[source]
        if region.sum() < 8:
            yield replace(surface, view=view, default_visible=False)
            continue
        yield _mesh(part, names[part], direction, palette, rim, clipped[region],
                    normals=rim_normals, recess=rim_depth, view=view)
        a, b = boundary[mask[owner]].T
        if len(a) >= 4:
            n = len(rim)
            wall = np.column_stack((b, a, a+n, b, a+n, b+n)).reshape(-1, 3)
            # Cut plane normals keep small triangles from catching isolated highlights.
            wall_normals = np.broadcast_to([sign, 0., 0.], layers.shape)
            yield _mesh(part, names[part], direction, ("#89b7c2", "#d9aa8e"),
                        layers, wall, normals=wall_normals, tissue=False, view=view)


def deep_structures(names):
    with np.load(DATA / "deep.npz", allow_pickle=False) as data:
        def build(key, parts, colors, vectors, *, limits=(), axis=1, visible=True):
            points, faces = _model(data[key]), data[key + "_faces"]
            if key.startswith("cerebellum"):
                # Stylized folia on the segmented envelope, not measured fissures.
                x, y, z = points.T
                angle = np.arctan2(y + .40 - .23 * (z + .51), np.hypot(x, z + .51) + .04)
                phase = angle * 76 + 2.7 * np.sin(z * 11 + x * 3) + .6 * np.sin(20 * x)
                points -= _normals(points, faces) * (.009 * (.5 + .5*np.cos(phase))**2)[:, None]
            normals = _normals(points, faces)
            regions = np.digitize(points[faces, axis].mean(axis=1), limits)
            for number, (part, palette, vector) in enumerate(zip(parts, colors, vectors, strict=True)):
                yield _mesh(part, names[part], Vec3(*vector), ("#54adbe", palette),
                            points, faces[regions == number], normals=normals, default_visible=visible)

        for side, s in (("L", 1), ("R", -1)):
            vent = I.LEFT_LATERAL_VENTRICLE if s == 1 else I.RIGHT_LATERAL_VENTRICLE
            for key, part, palette, vec in (
                ("vent", vent, "#80c7c9", (.36*s, .40, .12)),
                ("thalamus", I["THALAMUS_"+side], "#c28a7c", (.33*s, .12, -.16)),
                ("caudate", I["CAUDATE_NUCLEUS_"+side], "#c48470", (.40*s, .30, .22)),
                ("putamen", I["PUTAMEN_"+side], "#b47265", (.52*s, .08, .16)),
                ("hippo", I["HIPPOCAMPUS_"+side], "#de9979", (.50*s, -.26, -.14)),
                ("amygdala", I["AMYGDALA_"+side], "#ce867a", (.46*s, -.24, .30)),
                ("cerebellum", I["CEREBELLAR_HEMISPHERE_"+side], "#d89681", (.62*s, -.62, -.82)),
            ):
                yield from build(key+"_"+side, [part], [palette], [vec])
        for key, part, palette, vec in (
            ("accumbens", I.NUCLEUS_ACCUMBENS_SEPTAL, "#da8f77", (0, .06, .48)),
            ("plexus", I.CHOROID_PLEXUS_LATERAL, "#ae4350", (0, .42, -.12)),
            ("third", I.THIRD_VENTRICLE, "#80c7c9", (0, .26, .34)),
            ("fourth", I.FOURTH_VENTRICLE, "#80c7c9", (0, -.46, -.54)),
        ):
            yield from build(key, [part], [palette], [vec])
        yield from build("callosum", [I.CORPUS_CALLOSUM_SPLENIUM, I.CORPUS_CALLOSUM_BODY,
                                     I.CORPUS_CALLOSUM_GENU], ["#f5e4ca"] * 3,
                         [(0, .52, -.64), (0, .64, .04), (0, .54, .64)], limits=(-.13, .36), axis=2)
        yield from build("stem", [I.MEDULLA_OBLONGATA_PYRAMIDS, I.PONS_VAROLII,
                                  I.MIDBRAIN_TECTUM_TEGMENTUM], ["#c89d84", "#d7a68c", "#bc8772"],
                         [(0, -.98, -.10), (0, -.52, .14), (0, -.24, -.36)], limits=(-.50, -.22))


def dura(names):
    """Approximate the dural lining using the inner cranial BEM surface."""
    with np.load(DATA / "deep.npz", allow_pickle=False) as data:
        points = _model(data["vault"])
        faces = data["vault_faces"]
    inner = points * .993
    layers = np.vstack((points, inner))
    for section in (False, True):
        surface = faces[points[faces, 0].mean(1) > 0] if section else faces
        n = len(points)
        tris = [surface, surface[:, ::-1] + n]
        if section:
            edges = np.vstack([surface[:, [0, 1]], surface[:, [1, 2]], surface[:, [2, 0]]])
            _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
            a, b = edges[first[counts == 1]].T
            tris.append(np.column_stack((b, a, a+n, b, a+n, b+n)).reshape(-1, 3))
        part = I.DURA_MATER_CONVEXITY
        yield _mesh(part, names[part], Vec3(0, 1.18, .15), ("#56a8b8", "#eadac3"),
                    layers, np.vstack(tris), default_visible=False, opacity=.16,
                    view="interior" if section else "exterior")
