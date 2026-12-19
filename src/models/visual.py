"""ResNet-18 + DC-TCN lip reader, built from third_party/Lipreading_using_Temporal_Convolutional_Networks (not edited).

init:
  random        Ma et al.'s random initialisation
  lrw_video     checkpoints/lrw_resnet18_dctcn_video.pth          (needs use_boundary=False)
  lrw_boundary  checkpoints/lrw_resnet18_dctcn_video_boundary.pth (needs use_boundary=True)
Checkpoints are loaded with strict=True into the original 500-class model; only the classifier
(tcn.tcn_output) is then replaced by a new num_classes head. The boundary model's DC-TCN takes 512 ResNet
features + 1 boundary channel per frame (input 513), which matches the released checkpoint exactly.
"""
import torch
import torch.nn as nn

from src.common import add_third_party, load_paths

CKPT = {"lrw_video": ("lrw_resnet18_dctcn_video.pth", "video", False),
        "lrw_boundary": ("lrw_resnet18_dctcn_video_boundary.pth", "video", True),
        "lrw_audio_boundary": ("lrw_resnet18_dctcn_audio_boundary.pth", "audio", True)}

# configs/lrw_resnet18_dctcn(_boundary).json of the released models
DCTCN = dict(block_config=[3, 3, 3, 3], growth_rate_set=[384, 384, 384, 384], reduced_size=512,
             kernel_size_set=[3, 5, 7], dilation_size_set=[1, 2, 5], squeeze_excitation=True, dropout=0.2)


def build_lipreading(modality, use_boundary, num_classes=500, dropout=0.2):
    add_third_party()
    from lipreading.model import Lipreading
    opts = dict(DCTCN, dropout=dropout)
    return Lipreading(modality=modality, num_classes=num_classes, tcn_options={}, densetcn_options=opts,
                      backbone_type="resnet", relu_type="swish", width_mult=1.0, use_boundary=use_boundary)


def load_released(model, init, modality, use_boundary, paths=None):
    """Strict load. One allowed extension: a no-boundary checkpoint into a boundary model - the only tensor that
    differs is the DC-TCN input 1x1 conv (512 -> 513 input channels); its extra (boundary) column is zero-initialised,
    so the model starts out computing exactly what the checkpoint computed and learns to use the boundary."""
    fn, ck_mod, ck_boundary = CKPT[init]
    if ck_mod != modality or (ck_boundary and not use_boundary):
        raise ValueError(f"init={init} is a {ck_mod} model with use_boundary={ck_boundary}; requested modality="
                         f"{modality}, use_boundary={use_boundary} (to ablate boundaries of a boundary model use zero_boundary)")
    path = (paths or load_paths())["checkpoints_root"] / fn
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    if use_boundary and not ck_boundary:
        own = model.state_dict()
        for k, v in sd.items():
            if own[k].shape != v.shape:
                assert own[k].shape[1] == v.shape[1] + 1 and own[k].shape[0] == v.shape[0] and own[k].shape[2:] == v.shape[2:], k
                w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; sd[k] = w
    model.load_state_dict(sd, strict=True)  # raises on any other key/shape mismatch
    return str(path)


class LipReader(nn.Module):
    """forward(x, boundary=None): x video [B,T,H,W] or audio [B,S]; boundary [B,T] (float)."""

    def __init__(self, modality="video", init="random", use_boundary=False, num_classes=100, dropout=0.2,
                 paths=None):
        super().__init__()
        self.modality, self.use_boundary, self.init = modality, use_boundary, init
        self.zero_boundary = False  # ablation: keep the boundary input channel but feed zeros (set by build_model)
        self.net = build_lipreading(modality, use_boundary, 500, dropout)
        self.loaded_from = None
        if init != "random":
            self.loaded_from = load_released(self.net, init, modality, use_boundary, paths)
        in_f = self.net.tcn.tcn_output.in_features
        self.net.tcn.tcn_output = nn.Linear(in_f, num_classes)  # new head (PyTorch default init)

    def forward(self, x, boundary=None):
        B = x.size(0)
        lengths = [x.size(1)] * B
        b = boundary.unsqueeze(-1).to(x.dtype) if (self.use_boundary and boundary is not None) else None
        if b is not None and self.zero_boundary:
            b = torch.zeros_like(b)
        if self.use_boundary and b is None:
            raise ValueError("model uses boundaries but none were given")
        return self.net(x.unsqueeze(1), lengths=lengths, boundaries=b)

    def head_parameters(self):
        return list(self.net.tcn.tcn_output.parameters())


def visual_model(init="random", use_boundary=False, num_classes=100, dropout=0.2, paths=None):
    return LipReader("video", init, use_boundary, num_classes, dropout, paths)
