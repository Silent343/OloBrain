"""Repackage local FreeSurfer fsaverage data. Run only when rebuilding bundled assets.

See docs/scientific-basis.md for the exact inputs and the accompanying MGH license.
No network or additional runtime dependency is required.
"""
import base64
import gzip
from pathlib import Path
import sys
from xml.etree import ElementTree
import zlib

import numpy as np

DEST = Path(__file__).resolve().parents[1] / "src/olobrain/infrastructure/data"


def cortex(folder, side):
    arrays = {}
    for suffix, name in (("pial.surf", "pial"), ("white.surf", "white"),
                         ("sulc.shape", "sulc"), ("atlas-Desikan2006_seg-aparc_dseg.label", "labels")):
        path = folder / f"hemi-{side}_den-41k_{suffix}.gii"
        for node in ElementTree.parse(path).findall("DataArray"):
            if node.get("Encoding") != "GZipBase64Binary" or node.get("Endian") != "LittleEndian":
                raise ValueError(path)
            dtype = "<f4" if "FLOAT" in node.get("DataType") else "<i4"
            data = zlib.decompress(base64.b64decode(node.findtext("Data")))
            values = np.frombuffer(data, dtype=dtype).reshape(int(node.get("Dim0")), -1).squeeze()
            key = "faces" if node.get("Intent").endswith("TRIANGLE") else name
            if key == "faces" and "faces" in arrays:
                np.testing.assert_array_equal(values, arrays[key])
            arrays[key] = values.astype({"faces": "<u2", "labels": "u1", "sulc": "<f2"}.get(key, "<f4"))
    arrays["shadow"] = ambient_shadow(arrays["pial"], arrays["faces"])
    np.savez_compressed(DEST / f"cortex_{side}.npz", **arrays)


def ambient_shadow(points, faces):
    """Estimate ambient occlusion by projecting cortical samples into depth maps."""
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    for column in faces.T:
        np.add.at(normals, column, np.cross(b-a, c-a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    samples = np.vstack((points, (a+b+c)/3))
    blocked = np.zeros(len(points))
    total = np.zeros(len(points))
    for i in range(72):
        z = (i+.5)/36 - 1
        phi = i * np.pi * (3-np.sqrt(5))
        d = np.array([np.cos(phi)*np.sqrt(1-z*z), np.sin(phi)*np.sqrt(1-z*z), z])
        u = np.array([-np.sin(phi), np.cos(phi), 0])
        x, y, depth = (samples @ np.stack([u, np.cross(d, u), d]).T).T
        grid = ((x/2.4 + 64).astype(int) * 128 + (y/2.4 + 64).astype(int))
        zbuf = np.full(128**2, -np.inf)
        np.maximum.at(zbuf, grid, depth)
        weight = np.maximum(normals @ d, 0)
        total += weight
        shadow = np.clip((zbuf[grid]-depth-1.6)/4.5, 0, 1)
        blocked += weight * shadow[:len(points)]
    return (blocked / total).astype("<f2")


def surface(coords, passes):
    """Build shared voxel boundary quads and relax their vertices before triangulation."""
    lower = coords.min(axis=0) - 1
    mask = np.zeros(coords.max(axis=0) - lower + 2, dtype=bool)
    mask[tuple((coords - lower).T)] = True
    cells = []
    for axis in range(3):
        a, b, c = np.roll(np.eye(3, dtype=int), -axis, axis=0)
        for sign in (1, -1):
            xyz = np.argwhere(mask & ~np.roll(mask, -sign, axis=axis))
            start = xyz + lower + a * (sign > 0)
            corners = np.array([a * 0, b, b + c, c])[::sign]
            cells.append(start[:, None, :] + corners)
    points, indices = np.unique(np.concatenate(cells).reshape(-1, 3), axis=0, return_inverse=True)
    quads = indices.reshape(-1, 4)
    edges = np.roll(quads, -1, axis=1).ravel()
    degree = np.bincount(indices.ravel())[:, None]
    points = points.astype(float) - 0.5
    for _ in range(passes):
        neighbors = np.column_stack([np.bincount(indices.ravel(), points[edges, j]) for j in range(3)])
        points += 0.52 * (neighbors / degree - points)
    faces = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return points.astype("<f4"), faces.astype("<u4")


def segmentation(folder):
    raw = gzip.decompress((folder / "aseg.mgz").read_bytes())
    np.testing.assert_array_equal(np.frombuffer(raw, ">i4", 7), [1, 256, 256, 256, 1, 3, 0])
    np.testing.assert_array_equal(np.frombuffer(raw, ">f4", 15, 30),
                                  [1, 1, 1, -1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0])
    vol = np.frombuffer(raw, ">f4", 256**3, 284).reshape((256,) * 3, order="F").astype("u1")
    ijk = np.argwhere(vol)
    labels = vol[tuple(ijk.T)]
    # This specific 1 mm volume maps directly to left, superior, anterior.
    xyz = (ijk - 128) * [1, -1, 1]
    arrays = {}
    for key, ids in {
        "vent_L": [4, 5], "vent_R": [43, 44], "third": [14], "fourth": [15],
        "caudate_L": [11], "caudate_R": [50], "putamen_L": [12], "putamen_R": [51],
        "thalamus_L": [10], "thalamus_R": [49], "hippo_L": [17], "hippo_R": [53],
        "amygdala_L": [18], "amygdala_R": [54], "accumbens": [26, 58],
        "callosum": [251, 252, 253, 254, 255], "stem": [16],
        "cerebellum_L": [7, 8], "cerebellum_R": [46, 47], "plexus": [31, 63],
    }.items():
        points, faces = surface(xyz[np.isin(labels, ids)], 4 if key == "plexus" else 14)
        arrays[key] = points
        arrays[key + "_faces"] = faces
    skull = (folder / "inner_skull.surf").read_bytes()
    offset = skull.index(b"\n\n") + 2
    count, triangles = np.frombuffer(skull, ">i4", 2, offset)
    vertices = np.frombuffer(skull, ">f4", count * 3, offset + 8).reshape(-1, 3)
    arrays["vault"] = (vertices[:, [0, 2, 1]] * [-1, 1, 1]).astype("<f4")
    arrays["vault_faces"] = np.frombuffer(
        skull, ">i4", triangles * 3, offset + 8 + 12 * count
    ).reshape(-1, 3).astype("<u4")
    np.savez_compressed(DEST / "deep.npz", **arrays)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    for hemisphere in "LR":
        cortex(directory, hemisphere)
    segmentation(directory)
