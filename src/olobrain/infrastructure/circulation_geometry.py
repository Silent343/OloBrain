"""Schematic cerebral vessels and neural pathways for the teaching overlay."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from olobrain.domain.model import BrainActivityPhase as Phase, BrainPartId as I, BrainSnapshot, anatomy_system_for
from olobrain.infrastructure.brain_atlas import VESSELS
from olobrain.infrastructure.geometry import Vec3, _curve_points


@dataclass(frozen=True, slots=True)
class FlowRoute:
    key: str
    parts: tuple[I, ...]
    points: np.ndarray
    scene: Phase | None = None  # Vascular routes run independently of the neural scenes.
    arterial: bool = False
    directed: bool = True

    @property
    def kind(self) -> str:
        return "vascular" if self.scene is None else "neural"

    def active(self, state: BrainSnapshot) -> bool:
        return self.scene is None or (state.beating and self.scene == state.cycle.phase)

    def visible(self, state: BrainSnapshot, hovered_part: I | None) -> bool:
        return (
            (state.flow_enabled or hovered_part in self.parts)
            and state.explosion < 0.035
            and not state.fragment_offsets
            and all(anatomy_system_for(part) in state.visible_systems for part in self.parts)
        )


def _route(
    key: str, scene: Phase | None, parts: tuple[I, ...], path, *, arterial: bool = False, directed: bool = True
) -> FlowRoute:
    samples = _curve_points([p if isinstance(p, Vec3) else Vec3(*p) for p in path], 10)
    positions = np.asarray([(p.x, p.y, p.z) for p in samples], dtype=np.float32)
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    distances = np.linspace(0.0, float(lengths[-1]), 100)
    points = np.column_stack([np.interp(distances, lengths, positions[:, axis]) for axis in range(3)])
    return FlowRoute(key, parts, points.astype(np.float32), scene, arterial, directed)


def build_flow_routes() -> tuple[FlowRoute, ...]:
    """Build illustrative neural paths and major-vessel centerlines."""
    routes: list[FlowRoute] = []

    for part, key, _, _, _, _, path in VESSELS:
        is_arterial = part not in {
            I.SUPERIOR_SAGITTAL_AND_STRAIGHT_SINUS,
            I.VEIN_OF_GALEN_AND_TRANSVERSE_SINUSES,
        }
        routes.append(_route(
            key, None, (part,), path, arterial=is_arterial, directed="communicating_artery" not in key,
        ))

    # Sensory, language, and memory illustrations.
    routes.extend((
        _route(
            "dorsal_speech_stream_left",
            Phase.ARCUATE_BROCA_SYNTHESIS,
            (I.WERNICKE_AREA_L, I.ARCUATE_FASCICULUS_L, I.BROCA_PARS_OPERCULARIS_L),
            [(0.52, -0.08, -0.34), (0.54, 0.18, -0.36), (0.52, 0.34, -0.12), (0.50, 0.28, 0.18), (0.48, 0.14, 0.36)],
        ),
        _route(
            "ventral_temporal_language_left",
            Phase.WERNICKE_COMPREHENSION,
            (I.SUPERIOR_TEMPORAL_GYRUS_L, I.MIDDLE_TEMPORAL_GYRUS_L),
            [(0.52, -0.08, -0.34), (0.57, -0.12, -0.14), (0.56, -0.22, 0.02), (0.51, -0.24, 0.20)],
        ),
        _route(
            "thalamocortical_sensory_left",
            Phase.SENSORY_TRANSDUCTION,
            (I.THALAMUS_L, I.PRIMARY_SOMATOSENSORY_S1_L),
            [(0.11, 0.06, -0.10), (0.22, 0.28, -0.14), (0.34, 0.56, -0.18), (0.44, 0.78, -0.18)],
        ),
        _route(
            "thalamocortical_sensory_right",
            Phase.SENSORY_TRANSDUCTION,
            (I.THALAMUS_R, I.PRIMARY_SOMATOSENSORY_S1_R),
            [(-0.11, 0.06, -0.10), (-0.22, 0.28, -0.14), (-0.34, 0.56, -0.18), (-0.44, 0.78, -0.18)],
        ),
        _route(
            "optic_radiation_left",
            Phase.SENSORY_TRANSDUCTION,
            (I.GENICULATE_BODIES_LGN_MGN, I.OPTIC_RADIATION_MEYER_LOOP_L, I.PRIMARY_VISUAL_CALCARINE_V1_L),
            [(0.18, -0.06, -0.20), (0.34, -0.18, 0.04), (0.38, -0.16, -0.32), (0.26, -0.08, -0.66), (0.12, 0.0, -0.88)],
        ),
        _route(
            "optic_radiation_right",
            Phase.SENSORY_TRANSDUCTION,
            (I.GENICULATE_BODIES_LGN_MGN, I.OPTIC_RADIATION_MEYER_LOOP_R, I.PRIMARY_VISUAL_CALCARINE_V1_R),
            [(-0.18, -0.06, -0.20), (-0.34, -0.18, 0.04), (-0.38, -0.16, -0.32), (-0.26, -0.08, -0.66), (-0.12, 0.0, -0.88)],
        ),
        _route(
            "papez_memory_circuit_left",
            Phase.LIMBIC_HIPPOCAMPAL_INTEGRATION,
            (I.HIPPOCAMPUS_L, I.FORNIX_L, I.MAMMILLARY_BODIES, I.THALAMUS_L, I.CINGULATE_GYRUS_L),
            [(0.28, -0.22, -0.08), (0.22, -0.02, -0.32), (0.04, 0.22, -0.02), (0.02, -0.14, 0.02), (0.08, 0.08, -0.04), (0.07, 0.44, 0.12)],
        ),
    ))

    # Motor modulation and descending pathways.
    routes.extend((
        _route(
            "corticospinal_pyramidal_left",
            Phase.CORTICOSPINAL_EXECUTION,
            (I.PRIMARY_MOTOR_CORTEX_M1_L, I.INTERNAL_CAPSULE_CORTICOSPINAL_L, I.MEDULLA_OBLONGATA_PYRAMIDS),
            [(0.34, 0.74, -0.04), (0.26, 0.36, -0.04), (0.20, 0.06, -0.04), (0.12, -0.32, -0.10), (0.04, -0.82, -0.18), (-0.04, -1.08, -0.24)],
        ),
        _route(
            "corticospinal_pyramidal_right",
            Phase.CORTICOSPINAL_EXECUTION,
            (I.PRIMARY_MOTOR_CORTEX_M1_R, I.INTERNAL_CAPSULE_CORTICOSPINAL_R, I.MEDULLA_OBLONGATA_PYRAMIDS),
            [(-0.34, 0.74, -0.04), (-0.26, 0.36, -0.04), (-0.20, 0.06, -0.04), (-0.12, -0.32, -0.10), (-0.04, -0.82, -0.18), (0.04, -1.08, -0.24)],
        ),
        _route(
            "corticobulbar_speech_execution",
            Phase.CORTICOSPINAL_EXECUTION,
            (I.BROCA_PARS_OPERCULARIS_L, I.PRIMARY_MOTOR_CORTEX_M1_L, I.CRANIAL_NERVES_IX_X_XI_XII_LOWER),
            [(0.48, 0.14, 0.34), (0.46, 0.24, -0.02), (0.20, 0.04, -0.02), (0.08, -0.52, -0.14), (0.12, -0.84, -0.16)],
        ),
        _route(
            "cerebellar_dentatothalamocortical_loop",
            Phase.MOTOR_PLANNING_BASAL_CEREBELLAR,
            (I.CEREBELLAR_HEMISPHERE_R, I.DENTATE_AND_DEEP_CEREBELLAR_NUCLEI, I.THALAMUS_L, I.PRIMARY_MOTOR_CORTEX_M1_L),
            [(-0.34, -0.58, -0.62), (-0.12, -0.54, -0.48), (0.0, -0.26, -0.18), (0.11, 0.06, -0.10), (0.34, 0.68, -0.04)],
        ),
        _route(
            "basal_ganglia_direct_motor_loop",
            Phase.MOTOR_PLANNING_BASAL_CEREBELLAR,
            (I.PUTAMEN_L, I.GLOBUS_PALLIDUS_INTERNUS_L, I.THALAMUS_L, I.SUPPLEMENTARY_MOTOR_AREA_SMA_L),
            [(0.28, 0.04, 0.08), (0.17, -0.01, 0.02), (0.11, 0.06, -0.08), (0.08, 0.68, 0.22)],
        ),
        _route(
            "transcallosal_motor_sync",
            Phase.MOTOR_PLANNING_BASAL_CEREBELLAR,
            (I.PRIMARY_MOTOR_CORTEX_M1_L, I.CORPUS_CALLOSUM_BODY, I.PRIMARY_MOTOR_CORTEX_M1_R),
            [(0.42, 0.64, -0.04), (0.18, 0.38, 0.0), (0.0, 0.38, 0.0), (-0.18, 0.38, 0.0), (-0.42, 0.64, -0.04)],
        ),
    ))

    return tuple(routes)


def circulation_visible(state: BrainSnapshot) -> bool:
    """Displaced pieces no longer form a connected bioelectrical or vascular network."""
    return state.flow_enabled and state.explosion < 0.035 and not state.fragment_offsets
