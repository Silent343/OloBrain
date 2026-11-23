"""Regressions for independent picking across 139 brain parts and phase-gated bioelectrical flow."""

from __future__ import annotations

from dataclasses import replace
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from olobrain.application.controller import BrainController, GestureCoordinator, InteractionAction
from olobrain.domain.model import (
    AnatomicalElement, AnatomySystem, BrainActivityPhase as Phase, BrainPartId as I, GestureKind, HandObservation,
)
from olobrain.infrastructure.circulation_geometry import build_flow_routes, circulation_visible
from olobrain.infrastructure.geometry import build_brain_geometry
from olobrain.presentation.scene_layout import placement_matrix


class IndependentElementsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meshes = build_brain_geometry()

    def test_mesh_identities_cover_all_139_catalog_parts_without_collision(self) -> None:
        ownership: dict[str, set[I]] = {}
        for mesh in self.meshes:
            self.assertTrue(mesh.element_key)
            self.assertTrue(mesh.element_name)
            ownership.setdefault(mesh.element_key, set()).add(mesh.part_id)
        self.assertEqual(139, len(ownership))
        self.assertTrue(all(len(parts) == 1 for parts in ownership.values()))
        self.assertEqual(set(I), {m.part_id for m in self.meshes})

    def test_dragging_one_brain_structure_does_not_move_any_other_of_the_139(self) -> None:
        controller = BrainController()
        controller.toggle_explosion()
        for _ in range(30):
            controller.tick(0.05)
        target = next(m for m in self.meshes if m.part_id == I.ARCUATE_FASCICULUS_L)
        before = controller.snapshot()
        element = AnatomicalElement(target.part_id, target.element_key, target.element_name)
        self.assertTrue(controller.begin_fragment_drag(element))
        controller.move_grabbed_fragment(0.15, 0.08, 0.05)
        after = controller.snapshot()
        for mesh in self.meshes:
            e = mesh.explosion_vector
            args = ((e.x, e.y, e.z), mesh.part_id, 1.0, mesh.element_key)
            a, b = placement_matrix(before, *args), placement_matrix(after, *args)
            if mesh.element_key == target.element_key:
                self.assertFalse(np.allclose(a, b))
            else:
                np.testing.assert_array_equal(a, b)


class BioelectricAndVascularFlowTests(unittest.TestCase):
    def test_memory_and_motor_routes_follow_their_own_demo_scenes(self) -> None:
        controller = BrainController()
        controller.toggle_neural_flow()
        routes = {route.key: route for route in build_flow_routes()}
        seen = set()
        for _ in range(250):
            state = controller.tick(0.05)
            seen.add(state.cycle.phase)
            self.assertEqual(
                state.cycle.phase == Phase.LIMBIC_HIPPOCAMPAL_INTEGRATION,
                routes["papez_memory_circuit_left"].active(state),
            )
            self.assertEqual(
                state.cycle.phase == Phase.CORTICOSPINAL_EXECUTION,
                routes["corticospinal_pyramidal_left"].active(state),
            )
            self.assertTrue(routes["internal_carotid_artery_l"].active(state))
        self.assertEqual(6, len(seen))
        controller.toggle_realistic_activity()
        state = controller.snapshot()
        self.assertFalse(routes["thalamocortical_sensory_left"].active(state))
        self.assertTrue(routes["internal_carotid_artery_l"].active(state))

    def test_willis_connections_share_junctions_without_a_fixed_shunt_direction(self) -> None:
        routes = {route.key: route for route in build_flow_routes()}
        for side in ("l", "r"):
            pcom = routes[f"posterior_communicating_artery_{side}"]
            carotid = routes[f"internal_carotid_artery_{side}"]
            aca = routes[f"anterior_cerebral_artery_aca_{side}"]
            pca = routes[f"posterior_cerebral_artery_pca_{side}"]
            self.assertTrue(pcom.parts[0] in pca.parts)
            self.assertFalse(pcom.directed)
            np.testing.assert_array_equal(pcom.points[0], carotid.points[-1])
            np.testing.assert_array_equal(aca.points[0], carotid.points[-1])
        self.assertFalse(routes["anterior_communicating_artery_acom"].directed)
        for side in ("l", "r"):
            pcom = routes[f"posterior_communicating_artery_{side}"]
            pca = routes[f"posterior_cerebral_artery_pca_{side}"]
            self.assertLess(np.linalg.norm(pca.points - pcom.points[-1], axis=1).min(), 0.006)

    def test_hover_shows_only_linked_routes_and_respects_system_filters(self) -> None:
        controller = BrainController()
        routes = {route.key: route for route in build_flow_routes()}
        route = routes["thalamocortical_sensory_left"]
        self.assertTrue(route.visible(controller.snapshot(), I.THALAMUS_L))
        self.assertFalse(route.visible(controller.snapshot(), I.THALAMUS_R))
        controller.set_system_visibility(AnatomySystem.BASAL_GANGLIA_AND_DIENCEPHALON, False)
        self.assertFalse(route.visible(controller.snapshot(), I.PRIMARY_SOMATOSENSORY_S1_L))

    def test_venous_tributaries_flow_toward_confluence_and_out_to_each_side(self) -> None:
        routes = {route.key: route for route in build_flow_routes()}
        straight = routes["straight_sinus"].points
        np.testing.assert_array_equal(routes["great_cerebral_vein"].points[-1], straight[0])
        np.testing.assert_array_equal(routes["superior_sagittal_sinus"].points[-1], straight[-1])
        for side in ("l", "r"):
            np.testing.assert_array_equal(routes[f"transverse_sinus_{side}"].points[0], straight[-1])

    def test_exploded_brain_pauses_connected_axonal_flow(self) -> None:
        controller = BrainController()
        controller.toggle_neural_flow()
        self.assertTrue(circulation_visible(controller.snapshot()))
        controller.toggle_explosion()
        controller.tick(0.08)
        self.assertFalse(circulation_visible(controller.snapshot()))

    def test_index_and_pinky_hold_toggles_neural_flow_once(self) -> None:
        controller = BrainController()
        coordinator = GestureCoordinator(controller)
        hand = HandObservation(GestureKind.FLOW, 0.95, 0.5, 0.5, 0.5, 0.5, 1.0, 1, (), 0.0)
        coordinator.process(hand)
        self.assertEqual(
            InteractionAction.FLOW_CHANGED,
            coordinator.process(replace(hand, captured_at=0.6)).action,
        )
        self.assertTrue(controller.snapshot().flow_enabled)


if __name__ == "__main__":
    unittest.main()
