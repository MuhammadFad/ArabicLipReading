"""Audio ResNet-18 (1-D) + DC-TCN, initialised from the released LRW audio+boundary checkpoint, 100-word head.

Input: 16 kHz waveform windows of 29 x 640 = 18,560 samples; the 1-D ResNet downsamples by 640, giving
29 feature frames that line up with the video window and its boundary vector.
"""
from src.models.visual import LipReader


def audio_model(init="lrw_audio_boundary", use_boundary=True, num_classes=100, dropout=0.2, paths=None):
    return LipReader("audio", init, use_boundary, num_classes, dropout, paths)
