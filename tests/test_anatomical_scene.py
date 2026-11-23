"""Regressions for 3D neuroanatomical sections, watertight dura shell, and non-teleporting selections."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from olobrain.application.controller import BrainController, GestureCoordinator, InteractionAction
from olobrain.domain.model import AnatomySystem, BrainPartId as I, GestureKind, HandObservation
from olobrain.infrastructure.geometry import build_brain_geometry
from olobrain.presentation.scene_layout import object_drag, placement_matrix, scene_rotation, visible_mesh


class AnatomicalSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meshes = build_brain_geometry()

    def test_selection_never_changes_any_fragment_transform(self) -> None:
        controller = BrainController()
        controller.toggle_explosion()
        for _ in range(20):
            controller.tick(0.08)
        controller.begin_fragment_drag(I.WERNICKE_AREA_L)
        controller.move_grabbed_fragment(0.12, -0.07, 0.03)
        before = controller.snapshot()
        controller.select_part(I.WERNICKE_AREA_L)
        after = controller.snapshot()
        for mesh in self.meshes:
            e = mesh.explosion_vector
            np.testing.assert_array_equal(
                placement_matrix(before, (e.x, e.y, e.z), mesh.part_id, 1.0),
                placement_matrix(after, (e.x, e.y, e.z), mesh.part_id, 1.0),
            )

    def test_camera_drag_round_trips_through_rotated_model(self) -> None:
        state = replace(BrainController().snapshot(), rotation_x=0.6, rotation_y=1.2, rotation_z=-0.3)
        dx, dy, dz = object_drag(state, 0.10, -0.05, 0.02)
        result = scene_rotation(state)[:3, :3] @ np.asarray((dx * 4, -dy * 4, dz * 3))
        np.testing.assert_allclose(result, (0.40, 0.20, 0.06), atol=1e-6)

    def test_dura_mater_dissection_section_has_watertight_closed_thickness(self) -> None:
        section = next(m for m in self.meshes if m.part_id == I.DURA_MATER_CONVEXITY and m.view == "interior")
        edges = Counter()
        for a, b, c in section.faces:
            edges.update(tuple(sorted(edge)) for edge in ((a, b), (b, c), (c, a)))
        self.assertTrue(all(count == 2 for count in edges.values()))

    def test_exterior_and_interior_cortical_views_are_mutually_exclusive(self) -> None:
        state = BrainController().snapshot()
        surfaces = [m for m in self.meshes if m.part_id == I.SUPERIOR_FRONTAL_GYRUS_L and m.view != "all"]
        self.assertEqual({"exterior"}, {m.view for m in surfaces if visible_mesh(m, state)})
        state = replace(state, interior_view=True)
        self.assertEqual({"cutaway-left-far"}, {m.view for m in surfaces if visible_mesh(m, state)})
        state = replace(state, rotation_y=-1.12)
        self.assertEqual({"cutaway-left-near"}, {m.view for m in surfaces if visible_mesh(m, state)})
        state = replace(state, explosion=0.8)
        self.assertEqual({"exterior"}, {m.view for m in surfaces if visible_mesh(m, state)})

    def test_cutaway_keeps_opaque_cortical_rim_and_reveals_ventricles(self) -> None:
        controller = BrainController()
        controller.toggle_interior_view()
        state = controller.tick(0.2)
        visible = [mesh for mesh in self.meshes if visible_mesh(mesh, state)]
        cortical = [
            mesh for mesh in visible
            if mesh.part_id in {I.SUPERIOR_FRONTAL_GYRUS_L, I.SUPERIOR_FRONTAL_GYRUS_R}
        ]
        self.assertTrue(cortical)
        self.assertTrue(all(mesh.opacity == 1.0 for mesh in cortical))
        self.assertTrue(any(mesh.part_id == I.LEFT_LATERAL_VENTRICLE for mesh in visible))
        self.assertFalse(any(mesh.part_id == I.FALX_CEREBRI for mesh in visible))
        self.assertFalse(any(mesh.part_id == I.ARCUATE_FASCICULUS_L for mesh in visible))
        artery = next(mesh for mesh in self.meshes if mesh.part_id == I.MIDDLE_CEREBRAL_ARTERY_MCA_L)
        self.assertFalse(visible_mesh(artery, state))
        self.assertTrue(visible_mesh(artery, replace(state, flow_enabled=True)))
        self.assertGreater(abs(state.rotation_y), 0.8)
        controller.select_part(I.ARCUATE_FASCICULUS_L)
        self.assertTrue(any(
            mesh.part_id == I.ARCUATE_FASCICULUS_L and visible_mesh(mesh, controller.snapshot())
            for mesh in self.meshes
        ))

    def test_cerebellar_hemispheres_are_flattened_beneath_the_occipital_lobes(self) -> None:
        for part in (I.CEREBELLAR_HEMISPHERE_L, I.CEREBELLAR_HEMISPHERE_R):
            mesh = next(mesh for mesh in self.meshes if mesh.part_id == part)
            points = np.asarray([(v.x, v.y, v.z) for v in mesh.vertices])
            width, height, depth = np.ptp(points, axis=0)
            self.assertLess(height, 0.68 * min(width, depth))
            self.assertLess(points[:, 2].mean(), -0.48)

    def test_lateral_ventricles_include_a_separate_tapered_occipital_horn(self) -> None:
        for part in (I.LEFT_LATERAL_VENTRICLE, I.RIGHT_LATERAL_VENTRICLE):
            meshes = [mesh for mesh in self.meshes if mesh.part_id == part]
            self.assertGreaterEqual(len(meshes), 2)
            body, occipital_horn = meshes[:2]
            self.assertLess(min(v.z for v in occipital_horn.vertices), min(v.z for v in body.vertices))
            self.assertGreater(max(v.y for v in body.vertices) - min(v.y for v in body.vertices), 0.38)

    def test_middle_cerebral_artery_branches_share_the_trunk_selection(self) -> None:
        for side, part in ((1, I.MIDDLE_CEREBRAL_ARTERY_MCA_L), (-1, I.MIDDLE_CEREBRAL_ARTERY_MCA_R)):
            meshes = [mesh for mesh in self.meshes if mesh.part_id == part]
            self.assertGreaterEqual(len(meshes), 3)
            self.assertEqual({part.value}, {mesh.element_key for mesh in meshes})
            self.assertEqual(1, len({mesh.explosion_vector for mesh in meshes}))
            junction = np.array((side * 0.44, -0.02, 0.08))
            temporal = meshes[1]
            points = np.array([(v.x, v.y, v.z) for v in temporal.vertices])
            self.assertLess(np.linalg.norm(points - junction, axis=1).min(), 0.02)

    def test_medulla_pyramids_stay_grouped_with_the_tapered_medulla(self) -> None:
        medulla = [mesh for mesh in self.meshes if mesh.part_id == I.MEDULLA_OBLONGATA_PYRAMIDS]
        self.assertEqual(3, len(medulla))
        self.assertEqual({I.MEDULLA_OBLONGATA_PYRAMIDS.value}, {mesh.element_key for mesh in medulla})
        self.assertLess(max(abs(v.x) for v in medulla[0].vertices if v.y < -0.78), 0.06)

    def test_fourth_ventricle_is_behind_the_pons_and_joins_the_aqueduct(self) -> None:
        pons = next(mesh for mesh in self.meshes if mesh.part_id == I.PONS_VAROLII)
        ventricle = next(mesh for mesh in self.meshes if mesh.part_id == I.FOURTH_VENTRICLE)
        aqueduct = next(mesh for mesh in self.meshes if mesh.part_id == I.CEREBRAL_AQUEDUCT_SYLVIUS)
        self.assertLess(max(v.z for v in ventricle.vertices), pons.deformation_center.z)
        self.assertGreater(ventricle.deformation_center.y, pons.deformation_center.y - 0.06)
        self.assertLess(min((v - aqueduct.vertices[-1]).length() for v in ventricle.vertices), 0.018)

    def test_every_catalog_entry_can_be_revealed_from_either_view(self) -> None:
        controller = BrainController()
        for interior in (False, True):
            for part in controller.catalog:
                with self.subTest(part=part.identifier, interior=interior):
                    controller.reset_view()
                    if interior:
                        controller.toggle_interior_view()
                    controller.select_part(part.identifier)
                    state = controller.snapshot()
                    self.assertEqual(part.identifier, state.selected_part)
                    self.assertTrue(any(
                        mesh.part_id == part.identifier and visible_mesh(mesh, state)
                        for mesh in self.meshes
                    ))

    def test_thumb_down_opens_deep_dissection_once_without_moving_selection(self) -> None:
        controller = BrainController()
        controller.select_part(I.PRIMARY_MOTOR_CORTEX_M1_L)
        coordinator = GestureCoordinator(controller)

        def hand(t: float) -> HandObservation:
            return HandObservation(GestureKind.THUMB_DOWN, 0.95, 0.5, 0.5, 0.5, 0.5, 1.0, 1, (), t)

        coordinator.process(hand(1.0))
        self.assertEqual(InteractionAction.INTERIOR_VIEW_CHANGED, coordinator.process(hand(1.6)).action)
        self.assertEqual(InteractionAction.NONE, coordinator.process(hand(1.8)).action)
        self.assertTrue(controller.snapshot().interior_view)
        self.assertEqual(I.PRIMARY_MOTOR_CORTEX_M1_L, controller.snapshot().selected_part)


if __name__ == "__main__":
    unittest.main()
