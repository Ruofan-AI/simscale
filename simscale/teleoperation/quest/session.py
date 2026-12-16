"""Keep episode resets separate from the headset's run/pause controls (ported from romoya-issac-arena)."""


class SessionControl:
    def __init__(self, *, active=False):
        self.active = active
        self.waiting_for_pause = False
        self.host_reset_pending = False
        self._last_device_active = None

    def update(self, events):
        """Apply SDK state and report only resets initiated by the operator."""
        self._last_device_active = events.is_active
        if events.is_active is False:
            self.waiting_for_pause = False
        if events.is_active is not None:
            self.active = bool(events.is_active) and not self.waiting_for_pause
        if not events.should_reset:
            return False
        # reset(pause=False) returns a reset pulse while staying RUNNING.
        # A headset Reset pauses instead and must still take precedence.
        host_acknowledgement = self.host_reset_pending and events.is_active is True
        self.host_reset_pending = False
        return not host_acknowledgement

    def start(self, device=None):
        if self.waiting_for_pause:
            return
        self.active = True
        if device is not None:
            device.request_start()

    def pause(self, device=None):
        self.active = False
        if device is not None:
            self.waiting_for_pause = True
            device.request_stop()

    def reset(self, device=None, *, continue_running=False):
        """Reset the input pipeline after the scene and arm references reset."""
        self.active = continue_running
        # A headset Reset can arrive with PAUSED already acknowledged. Do not
        # wait for a second PAUSED frame: the next event may already be Play.
        self.waiting_for_pause = (
            device is not None and not continue_running and self._last_device_active is not False
        )
        self.host_reset_pending = device is not None and continue_running
        if device is not None:
            device.reset(pause=not continue_running)
