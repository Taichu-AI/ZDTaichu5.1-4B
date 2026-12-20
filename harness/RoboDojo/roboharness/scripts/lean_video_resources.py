"""Argument construction for the native RGB writer, without affecting other ffmpeg uses."""


def configure(args, threads=1):
    if not 1 <= threads <= 8:
        raise ValueError("native video thread count must be between 1 and 8")
    args = list(args)
    if (
        "rawvideo" not in args
        or "libx264" not in args
        or not args
        or not args[-1].endswith(".mp4")
    ):
        return args, False
    # Encoder options belong after -i; an option preceding -i limits the decoder.
    return [
        "-filter_threads",
        str(threads),
        "-filter_complex_threads",
        str(threads),
        *args[:-1],
        "-threads",
        str(threads),
        args[-1],
    ], True
