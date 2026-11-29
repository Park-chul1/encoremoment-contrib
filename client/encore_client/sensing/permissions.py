"""AVFoundation authorization for the Python desktop client on macOS."""


class MacCapturePermission:
    def __init__(self, sensor: str):
        self.sensor = sensor
        self.requested = False

    def check(self) -> bool | None:
        """True/False once decided, None while the system permission sheet is open."""
        try:
            import AVFoundation as av
        except ImportError as exc:
            raise RuntimeError("Install the macOS client requirements to enable capture.") from exc

        media = av.AVMediaTypeVideo if self.sensor == "camera" else av.AVMediaTypeAudio
        device = av.AVCaptureDevice
        status = device.authorizationStatusForMediaType_(media)
        if status == av.AVAuthorizationStatusNotDetermined:
            if not self.requested:
                # AVFoundation completes on a native queue. The GUI checks status
                # on its next tick, only while this session still wants capture.
                device.requestAccessForMediaType_completionHandler_(media, lambda granted: None)
                self.requested = True
            return None
        self.requested = False
        return status == av.AVAuthorizationStatusAuthorized
