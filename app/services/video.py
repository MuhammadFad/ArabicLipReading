"""Content-based video validation and word-interval helpers using the standard library."""
import math
import struct
from pathlib import Path
from typing import BinaryIO, NamedTuple, TypedDict


class VideoValidationError(ValueError):
    """Raised when an uploaded video cannot be safely inspected or used."""


class VideoMetadata(TypedDict):
    path: str
    duration_seconds: float
    size_bytes: int
    container: str
    video_codec: str


class _ISOBox(NamedTuple):
    kind: bytes
    payload_start: int
    box_end: int


class _EBMLElement(NamedTuple):
    element_id: int
    payload_start: int
    element_end: int
    unknown_size: bool


_SUPPORTED_MP4_CODECS = {
    b"avc1": "H.264",
    b"avc3": "H.264",
    b"av01": "AV1",
    b"mp4v": "MPEG-4 Visual",
    b"vp08": "VP8",
    b"vp09": "VP9",
}
_SUPPORTED_WEBM_CODECS = {
    "V_VP8": "VP8",
    "V_VP9": "VP9",
    "V_AV1": "AV1",
    "V_MPEG4/ISO/AVC": "H.264",
}


def resolve_video_path(value: object) -> str | None:
    """Extract a local path from Gradio's video value or file-data object."""
    if isinstance(value, (str, Path)):
        return str(value) if str(value) else None
    if isinstance(value, dict):
        candidate = value.get("path")
    else:
        candidate = getattr(value, "path", None)
    if isinstance(candidate, (str, Path)) and str(candidate):
        return str(candidate)
    return None


def validate_interval(start_time: float, end_time: float, duration: float) -> None:
    """Require a finite, non-empty word interval bounded by the video duration."""
    if not all(math.isfinite(value) for value in (start_time, end_time, duration)):
        raise VideoValidationError("Word timing values must be finite numbers.")
    if duration <= 0:
        raise VideoValidationError("Video duration must be greater than zero.")
    if start_time < 0 or end_time > duration or start_time >= end_time:
        raise VideoValidationError(
            "Word timing must satisfy 0 ≤ start time < end time ≤ video duration."
        )


def center_interval(duration: float, preferred_span: float = 1.0) -> tuple[float, float]:
    """Estimate a provisional interval centred in the clip; this is not speech detection."""
    if not math.isfinite(duration) or duration <= 0:
        raise VideoValidationError("A positive video duration is required for word timing.")
    if not math.isfinite(preferred_span) or preferred_span <= 0:
        raise ValueError("The preferred interval span must be a positive finite number.")
    span = min(duration, preferred_span)
    start_time = max(0.0, (duration - span) / 2.0)
    end_time = min(duration, start_time + span)
    validate_interval(start_time, end_time, duration)
    return start_time, end_time


def inspect_video(
    path: str | Path,
    *,
    max_size_bytes: int,
    max_duration_seconds: float,
) -> VideoMetadata:
    """Validate an MP4/MOV or WebM file and return container duration metadata."""
    try:
        video_path = Path(path).expanduser().resolve(strict=True)
        if not video_path.is_file():
            raise VideoValidationError("The selected video is not a regular file.")
        size_bytes = video_path.stat().st_size
    except OSError as exc:
        raise VideoValidationError("The selected video could not be accessed.") from exc

    if size_bytes == 0:
        raise VideoValidationError("The selected video file is empty.")
    if size_bytes > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise VideoValidationError(f"Video exceeds the {limit_mb:.0f} MB upload limit.")
    if not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
        raise ValueError("The configured maximum video duration must be positive.")

    try:
        with video_path.open("rb") as media_file:
            signature = media_file.read(16)
            media_file.seek(0)
            if len(signature) >= 8 and signature[4:8] == b"ftyp":
                duration, codec = _inspect_iso_bmff(media_file, size_bytes)
                container = "MP4/MOV"
            elif signature.startswith(b"\x1a\x45\xdf\xa3"):
                try:
                    duration, codec = _inspect_webm(media_file, size_bytes)
                except VideoValidationError:
                    fallback = _cv2_fallback_duration(video_path)
                    if fallback is None:
                        raise
                    duration, codec = fallback, "WebM"
                container = "WebM"
            else:
                raise VideoValidationError(
                    "Unsupported video content. Use a valid MP4, MOV, or WebM file."
                )
    except OSError as exc:
        raise VideoValidationError("The selected video could not be read.") from exc
    except (struct.error, OverflowError) as exc:
        raise VideoValidationError("The video container metadata is malformed.") from exc

    if not math.isfinite(duration) or duration <= 0:
        raise VideoValidationError("The video has no valid, finite duration.")
    if duration > max_duration_seconds:
        raise VideoValidationError(
            f"Video exceeds the {max_duration_seconds:g} second duration limit."
        )
    return VideoMetadata(
        path=str(video_path),
        duration_seconds=duration,
        size_bytes=size_bytes,
        container=container,
        video_codec=codec,
    )


def _iso_boxes(media_file: BinaryIO, start: int, end: int):
    """Yield bounded ISO-BMFF child boxes without reading media payloads."""
    position = start
    while position + 8 <= end:
        media_file.seek(position)
        header = media_file.read(8)
        if len(header) != 8:
            raise VideoValidationError("The video has a truncated MP4/MOV box header.")
        size, kind = struct.unpack(">I4s", header)
        header_size = 8
        if size == 1:
            extended = media_file.read(8)
            if len(extended) != 8:
                raise VideoValidationError("The video has a truncated extended box size.")
            size = struct.unpack(">Q", extended)[0]
            header_size = 16
        elif size == 0:
            size = end - position
        if size < header_size or position + size > end:
            raise VideoValidationError("The video contains an invalid MP4/MOV box size.")
        box_end = position + size
        yield _ISOBox(kind, position + header_size, box_end)
        position = box_end


def _inspect_iso_bmff(media_file: BinaryIO, file_size: int) -> tuple[float, str]:
    movie_box = None
    for box in _iso_boxes(media_file, 0, file_size):
        if box.kind == b"moov":
            movie_box = box
            break
    if movie_box is None:
        raise VideoValidationError("The MP4/MOV file has no movie metadata.")

    timescale = 0
    movie_duration = 0
    video_codec = None
    for box in _iso_boxes(media_file, movie_box.payload_start, movie_box.box_end):
        if box.kind == b"mvhd":
            timescale, movie_duration = _read_movie_header(media_file, box)
        elif box.kind == b"trak":
            video_codec = video_codec or _read_video_track(media_file, box)
    if not video_codec:
        raise VideoValidationError("The selected MP4/MOV file has no supported video track.")
    if timescale <= 0 or movie_duration <= 0:
        raise VideoValidationError("The MP4/MOV file has no valid duration metadata.")
    return movie_duration / timescale, video_codec


def _read_movie_header(media_file: BinaryIO, box: _ISOBox) -> tuple[int, int]:
    media_file.seek(box.payload_start)
    payload = media_file.read(min(box.box_end - box.payload_start, 32))
    if len(payload) < 20:
        raise VideoValidationError("The MP4/MOV movie header is truncated.")
    version = payload[0]
    if version == 0:
        timescale, duration = struct.unpack_from(">II", payload, 12)
        return timescale, duration
    if version == 1 and len(payload) >= 32:
        timescale = struct.unpack_from(">I", payload, 20)[0]
        duration = struct.unpack_from(">Q", payload, 24)[0]
        return timescale, duration
    raise VideoValidationError("The MP4/MOV movie header version is unsupported.")


def _read_video_track(media_file: BinaryIO, track_box: _ISOBox) -> str | None:
    for media_box in _iso_boxes(media_file, track_box.payload_start, track_box.box_end):
        if media_box.kind != b"mdia":
            continue
        handler_is_video = False
        media_information = None
        for box in _iso_boxes(media_file, media_box.payload_start, media_box.box_end):
            if box.kind == b"hdlr":
                media_file.seek(box.payload_start)
                handler = media_file.read(12)
                handler_is_video = len(handler) == 12 and handler[8:12] == b"vide"
            elif box.kind == b"minf":
                media_information = box
        if not handler_is_video or media_information is None:
            continue
        for minf_box in _iso_boxes(
            media_file,
            media_information.payload_start,
            media_information.box_end,
        ):
            if minf_box.kind != b"stbl":
                continue
            for sample_box in _iso_boxes(
                media_file,
                minf_box.payload_start,
                minf_box.box_end,
            ):
                if sample_box.kind == b"stsd":
                    codec = _read_sample_description(media_file, sample_box)
                    return _SUPPORTED_MP4_CODECS.get(codec)
    return None


def _read_sample_description(media_file: BinaryIO, box: _ISOBox) -> bytes | None:
    media_file.seek(box.payload_start)
    header = media_file.read(8)
    if len(header) != 8:
        raise VideoValidationError("The MP4/MOV sample description is truncated.")
    entry_count = struct.unpack_from(">I", header, 4)[0]
    if entry_count == 0:
        return None
    entry = media_file.read(8)
    if len(entry) != 8:
        raise VideoValidationError("The MP4/MOV video codec entry is truncated.")
    entry_size, codec = struct.unpack(">I4s", entry)
    if entry_size < 8 or media_file.tell() - 8 + entry_size > box.box_end:
        raise VideoValidationError("The MP4/MOV video codec entry has an invalid size.")
    return codec


def _read_ebml_vint(media_file: BinaryIO, *, is_id: bool) -> tuple[int, int, bool]:
    first_bytes = media_file.read(1)
    if not first_bytes:
        raise VideoValidationError("The WebM file has a truncated element header.")
    first = first_bytes[0]
    marker = 0x80
    length = 1
    while length <= (4 if is_id else 8) and not first & marker:
        marker >>= 1
        length += 1
    if length > (4 if is_id else 8):
        raise VideoValidationError("The WebM file has an invalid variable-length integer.")
    remainder = media_file.read(length - 1)
    if len(remainder) != length - 1:
        raise VideoValidationError("The WebM file has a truncated variable-length integer.")
    raw = bytes((first,)) + remainder
    value = int.from_bytes(raw, "big")
    if is_id:
        return length, value, False
    value &= (1 << (7 * length)) - 1
    unknown_size = value == (1 << (7 * length)) - 1
    return length, value, unknown_size


def _ebml_element_at(
    media_file: BinaryIO,
    position: int,
    parent_end: int,
) -> _EBMLElement:
    media_file.seek(position)
    _, element_id, _ = _read_ebml_vint(media_file, is_id=True)
    _, size, unknown_size = _read_ebml_vint(media_file, is_id=False)
    payload_start = media_file.tell()
    element_end = parent_end if unknown_size else payload_start + size
    if element_end > parent_end or element_end < payload_start:
        raise VideoValidationError("The WebM file contains an invalid element size.")
    return _EBMLElement(element_id, payload_start, element_end, unknown_size)


def _ebml_children(media_file: BinaryIO, start: int, end: int):
    position = start
    while position < end:
        element = _ebml_element_at(media_file, position, end)
        yield element
        if element.unknown_size:
            return
        position = element.element_end


def _read_ebml_uint(media_file: BinaryIO, element: _EBMLElement) -> int:
    size = element.element_end - element.payload_start
    if size < 1 or size > 8:
        raise VideoValidationError("The WebM integer metadata is invalid.")
    media_file.seek(element.payload_start)
    payload = media_file.read(size)
    if len(payload) != size:
        raise VideoValidationError("The WebM integer metadata is truncated.")
    return int.from_bytes(payload, "big")


def _read_ebml_string(media_file: BinaryIO, element: _EBMLElement) -> str:
    media_file.seek(element.payload_start)
    payload = media_file.read(element.element_end - element.payload_start)
    try:
        return payload.decode("ascii")
    except UnicodeDecodeError as exc:
        raise VideoValidationError("The WebM codec metadata is invalid.") from exc


def _read_ebml_float(media_file: BinaryIO, element: _EBMLElement) -> float:
    size = element.element_end - element.payload_start
    if size not in {4, 8}:
        raise VideoValidationError("The WebM duration metadata is invalid.")
    media_file.seek(element.payload_start)
    payload = media_file.read(size)
    if len(payload) != size:
        raise VideoValidationError("The WebM duration metadata is truncated.")
    return struct.unpack(">f" if size == 4 else ">d", payload)[0]


def _cv2_fallback_duration(path: Path) -> float | None:
    """Read video duration via OpenCV when WebM EBML uses unknown_size/streaming."""
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    if frames <= 0 or not math.isfinite(frames):
        count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
        frames = float(count)
    cap.release()
    if frames <= 0:
        return None
    if fps <= 0 or not math.isfinite(fps):
        fps = 25.0
def _scan_webm_cluster_duration(
    media_file: BinaryIO,
    start: int,
    end: int,
    timecode_scale: int,
) -> float | None:
    """Estimate WebM duration from Cluster timecodes when Info.Duration is omitted.

    Chromium/Edge MediaRecorder streams commonly omit the optional EBML Duration
    header while still writing valid Cluster (0x1F43B675) timecodes (0xE7).
    """
    max_tc: int | None = None
    last_step = 0
    prev_tc: int | None = None
    position = start
    while position < end:
        try:
            el = _ebml_element_at(media_file, position, end)
        except VideoValidationError:
            break
        if el.element_id == 0x1F43B675:  # Cluster
            child_end = min(el.element_end, end)
            cpos = el.payload_start
            while cpos < child_end:
                try:
                    sub = _ebml_element_at(media_file, cpos, child_end)
                except VideoValidationError:
                    break
                if sub.element_id == 0xE7:  # Timecode
                    try:
                        tc = _read_ebml_uint(media_file, sub)
                        if prev_tc is not None and tc > prev_tc:
                            last_step = tc - prev_tc
                        prev_tc = tc
                        max_tc = tc if max_tc is None else max(max_tc, tc)
                    except VideoValidationError:
                        pass
                    break
                if sub.unknown_size:
                    break
                cpos = sub.element_end
        if el.unknown_size:
            break
        position = el.element_end
    if max_tc is None or timecode_scale <= 0:
        return None
    # Add one cluster step (or 40ms default) so single-cluster clips are positive.
    total_units = max_tc + (last_step if last_step > 0 else max(1, int(40_000_000 / timecode_scale)))
    return total_units * timecode_scale / 1_000_000_000


def _inspect_webm(media_file: BinaryIO, file_size: int) -> tuple[float, str]:
    segment = None
    for element in _ebml_children(media_file, 0, file_size):
        if element.element_id == 0x18538067:
            segment = element
            break
    if segment is None:
        raise VideoValidationError("The WebM file has no Segment element.")

    timecode_scale = 1_000_000
    duration_units = None
    video_codec = None
    for element in _ebml_children(media_file, segment.payload_start, segment.element_end):
        if element.element_id == 0x1549A966:
            for info in _ebml_children(
                media_file,
                element.payload_start,
                element.element_end,
            ):
                if info.element_id == 0x2AD7B1:
                    timecode_scale = _read_ebml_uint(media_file, info)
                elif info.element_id == 0x4489:
                    duration_units = _read_ebml_float(media_file, info)
        elif element.element_id == 0x1654AE6B:
            video_codec = _read_webm_video_track(
                media_file,
                element.payload_start,
                element.element_end,
            )
        if duration_units is not None and video_codec:
            break
        if element.unknown_size:
            break

    if not video_codec:
        raise VideoValidationError("The selected WebM file has no supported video track.")
    if duration_units is not None and timecode_scale > 0:
        return duration_units * timecode_scale / 1_000_000_000, video_codec
    estimated = _scan_webm_cluster_duration(
        media_file,
        segment.payload_start,
        segment.element_end,
        timecode_scale,
    )
    if estimated is not None and math.isfinite(estimated) and estimated > 0:
        return estimated, video_codec
    raise VideoValidationError("The WebM file has no valid duration metadata.")


def _read_webm_video_track(
    media_file: BinaryIO,
    start: int,
    end: int,
) -> str | None:
    for track in _ebml_children(media_file, start, end):
        if track.element_id != 0xAE:
            continue
        track_type = None
        codec_id = None
        for metadata in _ebml_children(
            media_file,
            track.payload_start,
            track.element_end,
        ):
            if metadata.element_id == 0x83:
                track_type = _read_ebml_uint(media_file, metadata)
            elif metadata.element_id == 0x86:
                codec_id = _read_ebml_string(media_file, metadata)
        if track_type == 1 and codec_id:
            return _SUPPORTED_WEBM_CODECS.get(codec_id)
    return None


# ---------------------------------------------------------------------------------------------------------------
# Normalising custom recordings. Browser webcam recordings (MediaRecorder WebM) have no container duration, a
# nominal 1000 fps time base and variable frame timing, so neither the player's seek bar nor the 25 fps resampling
# can rely on them. Such files are re-encoded once to constant-25 fps H.264 MP4 (ffmpeg's fps filter picks frames by
# timestamp, like src/data/windowing.py). Constant-frame-rate MP4/MOV files (e.g. LRW-AR clips) are left untouched,
# so dataset-style uploads keep exact training parity.
# ---------------------------------------------------------------------------------------------------------------
NORMALIZED_PREFIX = "shafah25fps_"


def _ffmpeg_tool(name: str) -> str | None:
    import shutil
    import sys

    found = shutil.which(name)
    if found:
        return found
    env_bin = Path(sys.executable).parent / "Library" / "bin" / f"{name}.exe"
    return str(env_bin) if env_bin.is_file() else None


def probe_video_stream(path: str | Path) -> dict[str, object] | None:
    """ffprobe the first video stream -> {codec, r_frame_rate, avg_frame_rate, duration, format}; None if no ffprobe."""
    import json
    import subprocess

    ffprobe = _ffmpeg_tool("ffprobe")
    if ffprobe is None:
        return None
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,r_frame_rate,avg_frame_rate:format=format_name,duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        return None
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or [{}]
    fmt = data.get("format") or {}

    def rate(text: object) -> float:
        try:
            num, den = str(text).split("/")
            return float(num) / float(den) if float(den) else 0.0
        except (ValueError, ZeroDivisionError):
            return 0.0

    try:
        duration = float(fmt.get("duration"))
    except (TypeError, ValueError):
        duration = float("nan")
    return {
        "codec": streams[0].get("codec_name"),
        "r_frame_rate": rate(streams[0].get("r_frame_rate")),
        "avg_frame_rate": rate(streams[0].get("avg_frame_rate")),
        "duration": duration,
        "format": str(fmt.get("format_name", "")),
    }


def needs_normalization(path: str | Path) -> bool:
    """True for WebM / variable or implausible frame rate / missing duration; False for clean CFR MP4/MOV."""
    if Path(path).name.startswith(NORMALIZED_PREFIX):
        return False
    info = probe_video_stream(path)
    if info is None:
        return Path(path).suffix.lower() not in {".mp4", ".mov", ".m4v"}
    r, avg, dur = float(info["r_frame_rate"]), float(info["avg_frame_rate"]), float(info["duration"])
    if "mp4" not in str(info["format"]) and "mov" not in str(info["format"]):
        return True
    if not (math.isfinite(dur) and dur > 0):
        return True
    if not (5.0 <= avg <= 120.0) or abs(r - avg) > 0.01 * max(avg, 1.0):
        return True
    return False


def normalize_video_25fps(path: str | Path, out_dir: str | Path | None = None) -> Path:
    """Re-encode to constant 25 fps H.264 MP4 (video only) next to the source; returns the new path."""
    import subprocess
    import tempfile

    ffmpeg = _ffmpeg_tool("ffmpeg")
    if ffmpeg is None:
        raise VideoValidationError(
            "This recording needs converting (webcam/WebM or variable frame rate) but ffmpeg was not found. "
            "Install ffmpeg or launch the app from the project environment (run_app.bat)."
        )
    src = Path(path)
    target_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="shafah_norm_"))
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / f"{NORMALIZED_PREFIX}{src.stem}.mp4"
    proc = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-vf", "fps=25", "-an", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        msg = (proc.stderr or "").strip().splitlines()
        raise VideoValidationError("Could not convert the recording: " + (msg[-1] if msg else "ffmpeg failed"))
    return out


def same_video_file(a: str | Path, b: str | Path) -> bool:
    """True if two paths are the same video, also when Gradio serves a cached copy of the registered file
    (same file name and size in Gradio's cache folder)."""
    pa, pb = Path(a).expanduser(), Path(b).expanduser()
    try:
        if pa.resolve() == pb.resolve():
            return True
        na, nb = pa.name, pb.name
        if na.startswith("muted_") or nb.startswith("muted_"):  # Gradio's audio-stripped re-encode of the same file
            return na.removeprefix("muted_") == nb.removeprefix("muted_") and pa.is_file() and pb.is_file()
        return na == nb and pa.is_file() and pb.is_file() and pa.stat().st_size == pb.stat().st_size
    except OSError:
        return False
