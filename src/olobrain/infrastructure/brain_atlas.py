"""Template cerebral hemispheres, deep structures, posterior fossa, and major vessels."""

from __future__ import annotations

from dataclasses import replace

from olobrain.domain.model import BrainPartId as I, build_anatomy_catalog
from olobrain.infrastructure.geometry import AnatomicalMesh, Vec3, _ellipsoid, _tube
from olobrain.infrastructure.template_geometry import cortex, deep_structures, dura
from olobrain.infrastructure.fibers import bundles

NAMES: dict[I, str] = {part.identifier: part.display_name for part in build_anatomy_catalog()}

# Lifelike biological palettes (analysis_color, realistic_color)
MENINGES_COL = ("#56a8b8", "#dfd0c2")
VENTRICLE_COL = ("#2ccce4", "#6ccad8")

STRIATUM_COL = ("#5c9ce6", "#c87f75")
PALLIDUM_COL = ("#64b5f6", "#d1a496")
THALAMUS_COL = ("#4fc3f7", "#cc887c")
ENDOCRINE_COL = ("#7986cb", "#d67c74")

LIMBIC_COL = ("#26a69a", "#d68e7b")

BRAINSTEM_COL = ("#4db6ac", "#ae8272")
MEDULLA_COL = ("#4e9c9d", "#ba957d")
CEREBELLUM_COL = ("#2698a6", "#c97e72")
CRANIAL_NERVE_COL = ("#ffd54f", "#f0d88c")

ARTERIAL_COL = ("#ff5252", "#d92b27")
VENOUS_COL = ("#448aff", "#3868b4")

# Schematic vessel centerlines shared by the meshes and the flow overlay.
VENOUS_CONFLUENCE = (0.0, -0.16, -0.88)
GALEN_STRAIGHT_JUNCTION = (0.0, 0.04, -0.38)
VERTEBROBASILAR_JUNCTION = (0.0, -0.482, -0.104)
MCA_DIVISION = (0.44, -0.02, 0.08)

VESSELS = (
    (I.INTERNAL_CAROTID_ARTERY_L, "internal_carotid_artery_l", NAMES[I.INTERNAL_CAROTID_ARTERY_L], 0.017, ARTERIAL_COL,
     Vec3(0.42, -0.52, 0.42),
     ((0.13, -0.58, 0.08), (0.14, -0.42, 0.14), (0.13, -0.26, 0.18), (0.15, -0.15, 0.16))),
    (I.INTERNAL_CAROTID_ARTERY_R, "internal_carotid_artery_r", NAMES[I.INTERNAL_CAROTID_ARTERY_R], 0.017, ARTERIAL_COL,
     Vec3(-0.42, -0.52, 0.42),
     ((-0.13, -0.58, 0.08), (-0.14, -0.42, 0.14), (-0.13, -0.26, 0.18), (-0.15, -0.15, 0.16))),
    (I.ANTERIOR_CEREBRAL_ARTERY_ACA_L, "anterior_cerebral_artery_aca_l", NAMES[I.ANTERIOR_CEREBRAL_ARTERY_ACA_L], 0.013, ARTERIAL_COL,
     Vec3(0.24, 0.52, 0.68),
     ((0.15, -0.15, 0.16), (0.03, -0.12, 0.28), (0.025, 0.12, 0.44), (0.025, 0.34, 0.28), (0.025, 0.38, -0.18))),
    (I.ANTERIOR_CEREBRAL_ARTERY_ACA_R, "anterior_cerebral_artery_aca_r", NAMES[I.ANTERIOR_CEREBRAL_ARTERY_ACA_R], 0.013, ARTERIAL_COL,
     Vec3(-0.24, 0.52, 0.68),
     ((-0.15, -0.15, 0.16), (-0.03, -0.12, 0.28), (-0.025, 0.12, 0.44), (-0.025, 0.34, 0.28), (-0.025, 0.38, -0.18))),
    (I.ANTERIOR_COMMUNICATING_ARTERY_ACOM, "anterior_communicating_artery_acom", NAMES[I.ANTERIOR_COMMUNICATING_ARTERY_ACOM], 0.011, ARTERIAL_COL,
     Vec3(0.0, -0.20, 0.76),
     ((-0.03, -0.12, 0.28), (0.0, -0.115, 0.29), (0.03, -0.12, 0.28))),
    (I.MIDDLE_CEREBRAL_ARTERY_MCA_L, "middle_cerebral_artery_mca_l", NAMES[I.MIDDLE_CEREBRAL_ARTERY_MCA_L], 0.022, ARTERIAL_COL,
     Vec3(0.88, 0.08, 0.28),
     ((0.15, -0.15, 0.16), (0.30, -0.12, 0.14), MCA_DIVISION, (0.58, 0.14, -0.06), (0.56, 0.34, -0.26))),
    (I.MIDDLE_CEREBRAL_ARTERY_MCA_R, "middle_cerebral_artery_mca_r", NAMES[I.MIDDLE_CEREBRAL_ARTERY_MCA_R], 0.022, ARTERIAL_COL,
     Vec3(-0.88, 0.08, 0.28),
     ((-0.15, -0.15, 0.16), (-0.30, -0.12, 0.14), (-MCA_DIVISION[0], *MCA_DIVISION[1:]),
      (-0.58, 0.14, -0.06), (-0.56, 0.34, -0.26))),
    (I.BASILAR_AND_VERTEBRAL_ARTERIES, "basilar_and_vertebral_arteries", NAMES[I.BASILAR_AND_VERTEBRAL_ARTERIES], 0.017, ARTERIAL_COL,
     Vec3(0.0, -0.76, 0.48),
     (VERTEBROBASILAR_JUNCTION, (0.0, -0.395, -0.018), (0.0, -0.29, 0.01), (0.0, -0.22, 0.04))),
    (I.BASILAR_AND_VERTEBRAL_ARTERIES, "vertebral_artery_l", NAMES[I.BASILAR_AND_VERTEBRAL_ARTERIES], 0.012, ARTERIAL_COL,
     Vec3(0.0, -0.76, 0.48),
     ((0.10, -0.73, -0.31), (0.08, -0.616, -0.212), VERTEBROBASILAR_JUNCTION)),
    (I.BASILAR_AND_VERTEBRAL_ARTERIES, "vertebral_artery_r", NAMES[I.BASILAR_AND_VERTEBRAL_ARTERIES], 0.012, ARTERIAL_COL,
     Vec3(0.0, -0.76, 0.48),
     ((-0.10, -0.73, -0.31), (-0.08, -0.616, -0.212), VERTEBROBASILAR_JUNCTION)),
    (I.POSTERIOR_CEREBRAL_ARTERY_PCA_L, "posterior_cerebral_artery_pca_l", NAMES[I.POSTERIOR_CEREBRAL_ARTERY_PCA_L], 0.014, ARTERIAL_COL,
     Vec3(0.48, -0.32, -0.74),
     ((0.0, -0.22, 0.04), (0.14, -0.21, -0.04), (0.20, -0.18, -0.24), (0.16, -0.08, -0.56), (0.10, 0.02, -0.84))),
    (I.POSTERIOR_CEREBRAL_ARTERY_PCA_R, "posterior_cerebral_artery_pca_r", NAMES[I.POSTERIOR_CEREBRAL_ARTERY_PCA_R], 0.014, ARTERIAL_COL,
     Vec3(-0.48, -0.32, -0.74),
     ((0.0, -0.22, 0.04), (-0.14, -0.21, -0.04), (-0.20, -0.18, -0.24), (-0.16, -0.08, -0.56), (-0.10, 0.02, -0.84))),
    (I.POSTERIOR_CEREBRAL_ARTERY_PCA_L, "posterior_communicating_artery_l", NAMES[I.POSTERIOR_CEREBRAL_ARTERY_PCA_L], 0.008, ARTERIAL_COL,
     Vec3(0.48, -0.32, -0.74),
     ((0.15, -0.15, 0.16), (0.17, -0.19, 0.07), (0.14, -0.21, -0.04))),
    (I.POSTERIOR_CEREBRAL_ARTERY_PCA_R, "posterior_communicating_artery_r", NAMES[I.POSTERIOR_CEREBRAL_ARTERY_PCA_R], 0.008, ARTERIAL_COL,
     Vec3(-0.48, -0.32, -0.74),
     ((-0.15, -0.15, 0.16), (-0.17, -0.19, 0.07), (-0.14, -0.21, -0.04))),
    (I.SUPERIOR_SAGITTAL_AND_STRAIGHT_SINUS, "superior_sagittal_sinus", NAMES[I.SUPERIOR_SAGITTAL_AND_STRAIGHT_SINUS], 0.016, VENOUS_COL,
     Vec3(0.0, 1.08, -0.28),
     ((0.0, 0.27, 0.887), (0.0, 0.697, 0.49), (0.0, 0.858, -0.065), (0.0, 0.713, -0.514), (0.0, 0.41, -0.822), (0.0, 0.14, -0.963), VENOUS_CONFLUENCE)),
    (I.SUPERIOR_SAGITTAL_AND_STRAIGHT_SINUS, "straight_sinus", NAMES[I.SUPERIOR_SAGITTAL_AND_STRAIGHT_SINUS], 0.013, VENOUS_COL,
     Vec3(0.0, 1.08, -0.28),
     (GALEN_STRAIGHT_JUNCTION, (0.0, -0.06, -0.62), VENOUS_CONFLUENCE)),
    (I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES, "great_cerebral_vein", NAMES[I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES], 0.010, VENOUS_COL,
     Vec3(0.0, -0.22, -1.04),
     ((0.0, 0.11, -0.31), (0.0, 0.09, -0.35), GALEN_STRAIGHT_JUNCTION)),
    (I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES, "transverse_sinus_l", NAMES[I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES], 0.015, VENOUS_COL,
     Vec3(0.0, -0.22, -1.04),
     (VENOUS_CONFLUENCE, (0.26, -0.18, -0.84), (0.48, -0.22, -0.62))),
    (I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES, "transverse_sinus_r", NAMES[I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES], 0.015, VENOUS_COL,
     Vec3(0.0, -0.22, -1.04),
     (VENOUS_CONFLUENCE, (-0.26, -0.18, -0.84), (-0.48, -0.22, -0.62))),
)


def _owned(mesh: AnatomicalMesh, part: I, view: str | None = None) -> AnatomicalMesh:
    return replace(
        mesh,
        part_id=part,
        element_key=part.value,
        element_name=NAMES[part],
        view=view if view is not None else mesh.view,
    )


def build_brain_atlas() -> tuple[AnatomicalMesh, ...]:
    """Construct the complete 139-structure 3D brain atlas with seamless cortical hemispheres."""
    meshes: list[AnatomicalMesh] = []

    # =========================================================================
    # 1. MENINGES, CISTERNS & VENTRICULAR SYSTEM (14 structures)
    # =========================================================================
    meshes.extend(dura(NAMES))
    meshes.extend(cortex("L", NAMES))
    meshes.extend(cortex("R", NAMES))
    meshes.extend(deep_structures(NAMES))
    meshes.extend(bundles(NAMES))

    meshes.append(_owned(
        _ellipsoid(I.FALX_CEREBRI, Vec3(0.0, 0.38, 0.02), Vec3(0.010, 0.38, 0.86),
                   MENINGES_COL, Vec3(0.0, 1.06, 0.0), 12, 20, True, False, opacity=0.48),
        I.FALX_CEREBRI,
    ))
    meshes.append(_owned(
        _ellipsoid(I.TENTORIUM_CEREBELLI, Vec3(0.0, -0.24, -0.54), Vec3(0.56, 0.016, 0.38),
                   MENINGES_COL, Vec3(0.0, -0.38, -0.98), 12, 20, True, False, opacity=0.52),
        I.TENTORIUM_CEREBELLI,
    ))
    meshes.append(_owned(
        _ellipsoid(I.ARACHNOID_PIA_MATER, Vec3(0.0, 0.14, -0.02), Vec3(0.80, 0.78, 1.04),
                   ("#68c2ce", "#e8c4b8"), Vec3(0.0, 1.12, -0.22), 14, 22, True, False, opacity=0.18),
        I.ARACHNOID_PIA_MATER,
    ))

    meshes.append(_owned(
        _tube(I.FORAMEN_OF_MONRO_LEFT, [Vec3(0.055, 0.085, 0.129), Vec3(0.015, 0.023, 0.104)],
              0.018, VENTRICLE_COL, Vec3(0.20, 0.28, 0.26), 10, False, True),
        I.FORAMEN_OF_MONRO_LEFT,
    ))
    meshes.append(_owned(
        _tube(I.FORAMEN_OF_MONRO_RIGHT, [Vec3(-0.055, 0.085, 0.129), Vec3(-0.015, 0.023, 0.104)],
              0.018, VENTRICLE_COL, Vec3(-0.20, 0.28, 0.26), 10, False, True),
        I.FORAMEN_OF_MONRO_RIGHT,
    ))
    fourth_rostral_tip = Vec3(-.01, -.158, -.244)
    meshes.append(_owned(
        _tube(I.CEREBRAL_AQUEDUCT_SYLVIUS,
              [Vec3(-.01, -.052, -.105), Vec3(-.01, -.11, -.198), fourth_rostral_tip],
              0.013, VENTRICLE_COL, Vec3(0.0, -0.16, -0.44), 10, False, True),
        I.CEREBRAL_AQUEDUCT_SYLVIUS,
    ))
    meshes.append(_owned(
        _tube(I.FORAMINA_LUSCHKA_MAGENDIE,
              [Vec3(0.0, -0.49, -0.376), Vec3(0.0, -0.535, -0.405)],
              0.012, VENTRICLE_COL, Vec3(0.0, -0.68, -0.58), 10, False, False),
        I.FORAMINA_LUSCHKA_MAGENDIE,
    ))
    for side in (-1, 1):
        part = I.FORAMINA_LUSCHKA_MAGENDIE
        meshes.append(_owned(
            _tube(part, [Vec3(side * 0.077, -0.382, -0.361), Vec3(side * 0.132, -0.409, -0.345)],
                  0.011, VENTRICLE_COL, Vec3(0.0, -0.68, -0.58), 10, False, False),
            part,
        ))
    meshes.append(_owned(
        _ellipsoid(I.SEPTUM_PELLUCIDUM, Vec3(0.0, 0.20, 0.18), Vec3(0.010, 0.09, 0.15),
                   MENINGES_COL, Vec3(0.0, 0.50, 0.40), 12, 16, True, False),
        I.SEPTUM_PELLUCIDUM,
    ))

    # =========================================================================
    # Small nuclei without separate templates use schematic shapes.
    nuclei_ellipsoids = (
        (I.GLOBUS_PALLIDUS_EXTERNUS_L, Vec3(0.19, 0.02, 0.04), Vec3(0.042, 0.078, 0.11), PALLIDUM_COL, Vec3(0.44, 0.04, 0.10)),
        (I.GLOBUS_PALLIDUS_EXTERNUS_R, Vec3(-0.19, 0.02, 0.04), Vec3(0.042, 0.078, 0.11), PALLIDUM_COL, Vec3(-0.44, 0.04, 0.10)),
        (I.GLOBUS_PALLIDUS_INTERNUS_L, Vec3(0.15, -0.01, 0.02), Vec3(0.034, 0.062, 0.088), PALLIDUM_COL, Vec3(0.38, -0.02, 0.06)),
        (I.GLOBUS_PALLIDUS_INTERNUS_R, Vec3(-0.15, -0.01, 0.02), Vec3(0.034, 0.062, 0.088), PALLIDUM_COL, Vec3(-0.38, -0.02, 0.06)),
        (I.SUBTHALAMIC_NUCLEUS_STN_L, Vec3(0.10, -0.08, -0.04), Vec3(0.030, 0.022, 0.042), PALLIDUM_COL, Vec3(0.30, -0.14, 0.02)),
        (I.SUBTHALAMIC_NUCLEUS_STN_R, Vec3(-0.10, -0.08, -0.04), Vec3(0.030, 0.022, 0.042), PALLIDUM_COL, Vec3(-0.30, -0.14, 0.02)),
        (I.CLAUSTRUM_L, Vec3(0.31, 0.03, 0.05), Vec3(0.014, 0.11, 0.17), STRIATUM_COL, Vec3(0.60, 0.06, 0.12)),
        (I.CLAUSTRUM_R, Vec3(-0.31, 0.03, 0.05), Vec3(0.014, 0.11, 0.17), STRIATUM_COL, Vec3(-0.60, 0.06, 0.12)),
        (I.GENICULATE_BODIES_LGN_MGN, Vec3(0.21, -0.049, -0.16), Vec3(0.048, 0.031, 0.038), THALAMUS_COL, Vec3(0.0, -0.06, -0.42)),
        (I.GENICULATE_BODIES_LGN_MGN, Vec3(-0.21, -0.049, -0.16), Vec3(0.048, 0.031, 0.038), THALAMUS_COL, Vec3(0.0, -0.06, -0.42)),
        (I.HYPOTHALAMUS_AND_PITUITARY_STALK, Vec3(0.0, -0.10, 0.08), Vec3(0.052, 0.068, 0.078), ENDOCRINE_COL, Vec3(0.0, -0.26, 0.32)),
        (I.EPITHALAMUS_PINEAL_GLAND, Vec3(0.0, 0.03, -0.24), Vec3(0.034, 0.034, 0.044), ENDOCRINE_COL, Vec3(0.0, 0.10, -0.50)),
        (I.PITUITARY_GLAND_HYPOPHYSIS, Vec3(0.0, -0.20, 0.14), Vec3(0.044, 0.038, 0.044), ENDOCRINE_COL, Vec3(0.0, -0.44, 0.42)),
    )
    for part_id, center, radii, col, exp in nuclei_ellipsoids:
        meshes.append(_owned(_ellipsoid(part_id, center, radii, col, exp, 16, 22, True, True), part_id))

    # =========================================================================
    # Paired mammillary bodies, stalk and cerebral peduncles.
    for side in (-1, 1):
        part = I.MAMMILLARY_BODIES
        meshes.append(_owned(_ellipsoid(part, Vec3(side*.027, -.145, .037), Vec3(.023, .022, .025),
                                        LIMBIC_COL, Vec3(0, -.28, .16)), part))
    part = I.HYPOTHALAMUS_AND_PITUITARY_STALK
    meshes.append(_owned(_tube(part, [Vec3(0, -.128, .093), Vec3(0, -.185, .139)],
                               .013, ENDOCRINE_COL, Vec3(0, -.26, .32), tissue=True), part))

    for side in (-1, 1):
        part = I.CEREBRAL_PEDUNCLES_SUBSTANTIA_NIGRA
        meshes.append(_owned(
            _tube(part, [Vec3(side * 0.088, -0.09, -0.025), Vec3(side * 0.074, -0.19, -0.034),
                         Vec3(side * 0.052, -0.29, -0.068)],
                  0.045, BRAINSTEM_COL, Vec3(0.0, -0.24, 0.16), 20, True,
                  cross_section=(1.14, 0.8), radius_profile=(0.68, 1.0, 0.72)),
            part,
        ))
    for side in (-1, 1):
        part = I.MEDULLA_OBLONGATA_PYRAMIDS
        meshes.append(_owned(
            _tube(part, [Vec3(side * 0.034, -0.49, -0.167), Vec3(side * 0.032, -0.584, -0.219),
                         Vec3(side * 0.022, -0.70, -0.282)],
                  0.025, MEDULLA_COL, Vec3(0.0, -0.98, -0.10), 16, True,
                  radius_profile=(0.86, 1.0, 0.38)),
            part,
        ))
    meshes.append(_owned(
        _tube(I.RETICULAR_ACTIVATING_SYSTEM_ARAS,
              [Vec3(0.0, -0.74, -0.31), Vec3(0.0, -0.42, -0.245), Vec3(0.0, -0.16, -0.168)],
              0.026, ("#ffb74d", "#e09c68"), Vec3(0.0, -0.48, -0.40), 12, True, False),
        I.RETICULAR_ACTIVATING_SYSTEM_ARAS,
    ))

    meshes.append(_owned(
        _ellipsoid(I.CEREBELLAR_VERMIS_FLOCCULONODULAR, Vec3(0.0, -0.362, -0.564), Vec3(0.068, 0.147, 0.203),
                   CEREBELLUM_COL, Vec3(0.0, -0.64, -0.88), 72, 30, True, True, folia_freq=30.0),
        I.CEREBELLAR_VERMIS_FLOCCULONODULAR,
    ))
    meshes.append(_owned(
        _ellipsoid(I.DENTATE_AND_DEEP_CEREBELLAR_NUCLEI, Vec3(0.0, -0.36, -0.50), Vec3(0.18, 0.065, 0.072),
                   ("#81c784", "#d69e8e"), Vec3(0.0, -0.48, -0.68), 14, 20, True, False, gyral_freq=8.0),
        I.DENTATE_AND_DEEP_CEREBELLAR_NUCLEI,
    ))

    # Schematic proximal cranial nerve groups.
    # Separate proximal segments by side. Only the optic chiasm meets at the midline.
    sensory = I.CRANIAL_NERVES_I_II_SENSORY
    ocular = I.CRANIAL_NERVES_III_IV_VI_OCULOMOTOR
    lateral = I.CRANIAL_NERVES_V_VII_VIII_CPA
    lower = I.CRANIAL_NERVES_IX_X_XI_XII_LOWER
    displacement = {
        sensory: Vec3(0, -.30, .66), ocular: Vec3(0, -.42, .50),
        lateral: Vec3(0, -.58, .32), lower: Vec3(0, -.84, .24),
    }
    for side in (-1, 1):
        for part, radius, path in (
            (sensory, .011, [(.105, -.205, .34), (.128, -.24, .475), (.117, -.23, .598)]),
            (sensory, .019, [(.14, -.212, .401), (.074, -.19, .283), (0, -.19, .175),
                             (.095, -.147, .08), (.167, -.092, -.063), (.224, -.052, -.155)]),
            (ocular, .009, [(.038, -.176, -.075), (.081, -.217, .056), (.145, -.212, .245)]),
            (ocular, .005, [(.049, -.182, -.239), (.157, -.195, -.15), (.162, -.20, .058), (.155, -.21, .241)]),
            (ocular, .007, [(.035, -.482, -.109), (.052, -.394, .03), (.124, -.234, .206)]),
            (lateral, .018, [(.147, -.335, -.121), (.219, -.329, -.047), (.298, -.314, .045)]),
            (lateral, .008, [(.12, -.436, -.18), (.187, -.447, -.142), (.271, -.441, -.083)]),
            (lateral, .012, [(.12, -.449, -.209), (.186, -.461, -.164), (.265, -.459, -.106)]),
            (lower, .007, [(.109, -.487, -.267), (.16, -.51, -.234), (.23, -.535, -.204)]),
            (lower, .009, [(.102, -.538, -.282), (.154, -.549, -.236), (.225, -.558, -.216)]),
            (lower, .006, [(.063, -.73, -.328), (.124, -.606, -.29), (.214, -.567, -.228)]),
            (lower, .008, [(.052, -.58, -.224), (.116, -.61, -.161), (.17, -.633, -.139)]),
        ):
            meshes.append(_owned(_tube(part, [Vec3(side*x, y, z) for x, y, z in path],
                                       radius, CRANIAL_NERVE_COL, displacement[part], 10, False, False,
                                       taper=.22), part))

    # =========================================================================
    # 8. CEREBROVASCULAR CIRCULATION: CIRCLE OF WILLIS & VENOUS SINUSES (12)
    # =========================================================================
    for part_id, key, _, radius, col, exp, path in VESSELS:
        pts = [Vec3(*p) for p in path]
        meshes.append(
            _owned(
                _tube(part_id, pts, radius, col, exp, 16, False, False, curve_steps=8,
                      taper=0.50 if key.startswith("middle_cerebral_artery") else 0.0),
                part_id,
            )
        )

    for part, side in ((I.MIDDLE_CEREBRAL_ARTERY_MCA_L, 1), (I.MIDDLE_CEREBRAL_ARTERY_MCA_R, -1)):
        exp = Vec3(side * 0.88, 0.08, 0.28)
        for radius, path in (
            (0.016, (MCA_DIVISION, (0.51, -0.072, -0.10), (0.53, -0.092, -0.30), (0.43, -0.095, -0.51))),
            (0.012, ((0.58, 0.14, -0.06), (0.59, 0.21, 0.09), (0.50, 0.27, 0.28))),
            (0.010, ((0.53, -0.092, -0.30), (0.57, -0.18, -0.36), (0.51, -0.22, -0.49))),
        ):
            meshes.append(_owned(
                _tube(part, [Vec3(side * x, y, z) for x, y, z in path],
                      radius, ARTERIAL_COL, exp, 16, default_visible=False, curve_steps=8, taper=0.68),
                part,
            ))

    return tuple(meshes)


build_cardiac_atlas = build_brain_atlas
