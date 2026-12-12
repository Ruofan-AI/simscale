"""Finger contact sensor for CPU physics; import after Kit starts."""

import isaaclab.sensors.sensor_base as sensor_base
import isaaclab_physx.sensors.contact_sensor.contact_sensor as physx_contact_sensor
from isaaclab_physx.sensors.contact_sensor import ContactSensor

from simscale.utils.warp_replay import replayed_launches


class ReplayedContactSensor(ContactSensor):
    """Isaac Lab's PhysX contact sensor, with its per-step Warp launches replayed on the CPU.

    A sensor with a history (``grasp.average_substeps``) refreshes on every physics step:
    four Warp launches (timestamp, forces and history, contact points, bookkeeping), each
    packing up to 30 arguments in Python. Isaac Lab captures the same launches into a CUDA
    graph on the GPU, under the contract that they touch only preallocated, pointer-stable
    buffers. On the CPU there is no graph, so they replay from recorded launches instead:
    the same kernels on the same buffers in the same order, so the data is unchanged.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._launches = {}

    def update(self, dt, force_recompute=False):
        if str(self._device).startswith("cuda"):
            return super().update(dt, force_recompute=force_recompute)
        with replayed_launches(self._launches, sensor_base, physx_contact_sensor):
            super().update(dt, force_recompute=force_recompute)
