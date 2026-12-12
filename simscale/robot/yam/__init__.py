"""YAM bimanual robot package.

``yam.py`` builds the two single-arm articulations from the YAM :class:`RobotSpec`
(``configs/robot/yam.yaml``). The USD assets live in ``arm/`` and ``workstation/``.
"""

from .yam import YAM_DIR, YAM_STATION_ONLY_DIR, build_articulations

__all__ = ["YAM_DIR", "YAM_STATION_ONLY_DIR", "build_articulations"]
