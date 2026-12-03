"""Stand-in for decord, which has no aarch64 wheel: SAM3 imports it with its video and training modules, but the
image segmentation the perception server runs never reads a video. Any use raises."""


class _Unavailable:
    def __init__(self, *args, **kwargs):
        raise ImportError("decord is not installed on this Orin (image-only SAM3 server)")


VideoReader = _Unavailable


def cpu(*args, **kwargs):
    raise ImportError("decord is not installed on this Orin (image-only SAM3 server)")
