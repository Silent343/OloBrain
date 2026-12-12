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

    def test_segmented_cerebellum_occupies_the_posterior_fossa(self) -> None:
        for part, side in ((I.CEREBELLAR_HEMISPHERE_L, 1), (I.CEREBELLAR_HEMISPHERE_R, -1)):
            mesh = next(m for m in self.meshes if m.part_id == part)
            points = np.asarray([(v.x, v.y, v.z) for v in mesh.vertices])
            self.assertGreater(len(points), 15000)
            self.assertGreater(side * points[:, 0].mean(), .20)
            self.assertLess(points[:, 1].max(), 0)
            self.assertLess(points[:, 2].mean(), -.48)
            self.assertLess(np.ptp(points[:, 1]), np.ptp(points[:, 2]))

    def test_segmented_ventricles_have_frontal_occipital_and_temporal_extents(self) -> None:
        for part, side in ((I.LEFT_LATERAL_VENTRICLE, 1), (I.RIGHT_LATERAL_VENTRICLE, -1)):
            mesh = next(m for m in self.meshes if m.part_id == part)
            xyz = np.asarray([(v.x*side, v.y, v.z) for v in mesh.vertices])
            self.assertGreater(len(xyz), 9000)
            self.assertTrue(np.any(xyz[:, 2] > .45))
            self.assertTrue(np.any(xyz[:, 2] < -.45))
            self.assertTrue(np.any((xyz[:, 1] < -.23) & (xyz[:, 0] > .25)))

    def test_surface_shading_and_fiber_meshes_are_well_formed(self) -> None:
        for mesh in self.meshes:
            if mesh.vertex_normals:
                self.assertEqual(len(mesh.vertices), len(mesh.vertex_normals))
                self.assertTrue(all(np.isfinite([n.x, n.y, n.z]).all() for n in mesh.vertex_normals))
            if mesh.recess:
                self.assertEqual(len(mesh.vertices), len(mesh.recess))
                self.assertLessEqual(max(mesh.recess), 1)
                self.assertGreaterEqual(min(mesh.recess), 0)
        for part in (I.INSULAR_CORTEX_L, I.INSULAR_CORTEX_R, I.PRIMARY_MOTOR_CORTEX_M1_L):
            mesh = next(m for m in self.meshes if m.part_id == part and m.view == "exterior")
            self.assertGreater(len(mesh.recess), 1000)
            if part == I.PRIMARY_MOTOR_CORTEX_M1_L:
                self.assertGreater(np.ptp(mesh.recess), .5)
            else:
                # Unlike an exposed gyrus, most of the insula is deeply recessed.
                self.assertGreater(np.mean(mesh.recess), .70)

    def test_detached_parcel_has_a_matching_white_boundary_and_closed_edges(self) -> None:
        patches = [m for m in self.meshes if m.part_id == I.PRIMARY_MOTOR_CORTEX_M1_L
                   and m.view == "exterior"]
        self.assertEqual(len(patches), 2)
        self.assertEqual(patches[0].explosion_vector, patches[1].explosion_vector)
        edges = Counter()
        for mesh in patches:
            for a, b, c in mesh.faces:
                for i, j in ((a, b), (b, c), (c, a)):
                    edges[frozenset((mesh.vertices[i], mesh.vertices[j]))] += 1
        self.assertTrue(all(n == 2 for n in edges.values()))

    def test_fiber_layer_opens_then_tracks_the_facing_hemisphere(self) -> None:
        controller = BrainController()
        controller.toggle_fibers()
        state = controller.tick(.2)
        self.assertTrue(state.interior_view)
        self.assertTrue(state.fibers_visible)
        for yaw, part, opposite in ((1.2, I.ARCUATE_FASCICULUS_R, I.ARCUATE_FASCICULUS_L),
                                    (-1.2, I.ARCUATE_FASCICULUS_L, I.ARCUATE_FASCICULUS_R)):
            visible = {m.part_id for m in self.meshes if visible_mesh(m, replace(state, rotation_y=yaw))}
            self.assertIn(part, visible)
            self.assertNotIn(opposite, visible)
        controller.select_part(I.ARCUATE_FASCICULUS_L)
        state = controller.tick(.2)
        self.assertLess(state.rotation_y, 0)
        self.assertFalse(state.fibers_visible)
        self.assertEqual({I.ARCUATE_FASCICULUS_L}, {
            m.part_id for m in self.meshes if m.view == "fibers" and visible_mesh(m, state)
        })
        controller.reset_view()
        self.assertFalse(controller.snapshot().fibers_visible)

    def test_motor_fascicles_converge_and_cross_in_the_lower_medulla(self) -> None:
        for part, side in ((I.INTERNAL_CAPSULE_CORTICOSPINAL_L, 1), (I.INTERNAL_CAPSULE_CORTICOSPINAL_R, -1)):
            mesh = next(m for m in self.meshes if m.part_id == part)
            xyz = np.asarray([(v.x*side, v.y, v.z) for v in mesh.vertices])
            crown = xyz[xyz[:, 1] > .5, 0]
            capsule = xyz[np.abs(xyz[:, 1] - .06) < .04, 0]
            self.assertGreater(np.ptp(crown), 3*np.ptp(capsule))
            self.assertGreater(capsule.min(), 0)
            self.assertLess(xyz[xyz[:, 1] < -.72, 0].mean(), 0)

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
        self.assertLess(max(abs(v.x) for v in medulla[0].vertices if v.y < -0.727), 0.06)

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
