"""Fixed-length 25 fps windows centred on the target word, by timestamp.

Output frame k (on a 25 fps grid starting at t=0) covers [k/25, (k+1)/25). Its pixels come from the source
frame whose time span contains the output frame's centre (k+0.5)/25, i.e. src = floor((k+0.5)/25 * fps_src).
This resamples 29.97/30/23.98 fps clips to 25 fps by timestamp (nearest frame) and is the identity for 25 fps.

The window is T=29 output frames whose middle frame (index T//2 = 14) is the frame containing the word
centre (start+end)/2. Output frames that fall before the clip start or after its end are padded by
repeating the first/last source frame (`valid` marks real frames). The boundary vector uses the same
frame-centre rule as src/boundaries.py, on the window's 25 fps grid. Audio (16 kHz) uses the same window:
samples [k0*640, (k0+T)*640), zero-padded outside the wav (640 samples = one 25 fps frame).
"""
import numpy as np

FPS = 25.0
T_WIN = 29
SR = 16000
SAMPLES_PER_FRAME = SR // int(FPS)  # 640


def window_frames(n_src, fps_src, start, end, T=T_WIN, fps=FPS):
    """-> (k, src_idx, valid, boundary) arrays of length T."""
    centre = 0.5 * (start + end)
    kc = int(np.floor(centre * fps))
    k = np.arange(T) + kc - T // 2
    src = np.floor((k + 0.5) / fps * fps_src).astype(np.int64)
    valid = (src >= 0) & (src < n_src)
    src = np.clip(src, 0, n_src - 1)
    t_mid = (k + 0.5) / fps
    b = ((t_mid >= start) & (t_mid < end)).astype(np.uint8)
    if b.sum() == 0:
        b[T // 2] = 1  # word shorter than one frame: mark the frame containing its centre
    return k, src, valid, b


def window_audio(wav, k0, T=T_WIN):
    """wav: 1-D int16/float array at 16 kHz -> T*640 samples starting at frame k0 (zero padded)."""
    n = T * SAMPLES_PER_FRAME
    s0 = k0 * SAMPLES_PER_FRAME
    out = np.zeros(n, dtype=wav.dtype)
    a, b = max(s0, 0), min(s0 + n, len(wav))
    if b > a:
        out[a - s0:b - s0] = wav[a:b]
    return out
