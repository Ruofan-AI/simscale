"""Action terms; import after Kit starts."""

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass


class HeldJointPositionAction(JointPositionAction):
    """Absolute joint-position targets, written once per control step.

    Isaac Lab applies every action term before each physics step of a control step. An
    absolute position target is the same at all of them, and nothing writes these joints'
    targets in between, so the repeated writes change nothing. On the CPU each costs a joint
    index resolution and a Warp launch in Python: at 25 physics steps per control step, a
    fifth of the step's time.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._written = False

    def process_actions(self, actions):
        super().process_actions(actions)
        self._written = False

    def apply_actions(self):
        if not self._written:
            super().apply_actions()
            self._written = True


@configclass
class HeldJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = HeldJointPositionAction
