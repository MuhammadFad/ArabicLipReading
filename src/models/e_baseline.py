"""Daou et al. (2025), visual only (Table 7), https://doi.org/10.3390/technologies13010026.

3D conv + ResNet-18 -> [B,T,512] -> MS-TCN -> mean over valid frames -> 100 logits.
Architecture details follow crns-smartvision/lrwar (bc60f01), config/config_train.yaml and
src/models/lr_{frontend,backend}.py. Use the video width (512), not the fusion width (1024).
The public code uses channel-wise PReLU, including in the 3D stem (the text says ReLU).
"""
import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        stride = 1 if cin == cout else 2
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu1 = nn.PReLU(cout)
        self.relu2 = nn.PReLU(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = self.relu1(self.bn1(self.conv1(x)))
        return self.relu2(self.bn2(self.conv2(h)) + self.downsample(x))


class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(64), nn.PReLU(64), nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.resnet_trunk = nn.Sequential()
        cin = 64
        for i, cout in enumerate((64, 128, 256, 512), 1):
            stage = nn.Sequential(BasicBlock(cin, cout), BasicBlock(cout, cout))
            self.resnet_trunk.add_module(f"layer{i}", stage)
            cin = cout
        self.resnet_trunk.add_module("avgpool", nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        b, t = x.shape[:2]
        x = self.frontend3D(x.unsqueeze(1)).transpose(1, 2).flatten(0, 1)
        return self.resnet_trunk(x).reshape(b, t, 512)


class Branch(nn.Module):
    def __init__(self, cin, kernel, dilation):
        super().__init__()
        self.trim = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(cin, 256, kernel, dilation=dilation, padding=2 * self.trim)
        self.batchnorm = nn.BatchNorm1d(256)
        self.non_lin = nn.PReLU(256)

    def forward(self, x):
        # The reference does BN before trimming the extra frames on both sides.
        h = self.batchnorm(self.conv(x))
        return self.non_lin(h[:, :, self.trim:-self.trim].contiguous())


class ScaleBlock(nn.Module):
    def __init__(self, cin, dilation, dropout):
        super().__init__()
        self.first = nn.ModuleList(Branch(cin, k, dilation) for k in (3, 5, 7))
        self.second = nn.ModuleList(Branch(768, k, dilation) for k in (3, 5, 7))
        self.drop = nn.Dropout(dropout)
        # In the released backend all four blocks project the residual, even at 768 -> 768.
        self.downsample = nn.Conv1d(cin, 768, 1)
        self.relu_final = nn.PReLU(768)

    def forward(self, x):
        h = self.drop(torch.cat([branch(x) for branch in self.first], dim=1))
        h = self.drop(torch.cat([branch(h) for branch in self.second], dim=1))
        return self.relu_final(h + self.downsample(x))


def temporal_mean(x, lengths):
    if lengths is None:
        return x.mean(-1)
    valid = torch.arange(x.size(-1), device=x.device)[None, :] < lengths[:, None]
    return (x * valid[:, None, :]).float().sum(-1) / lengths[:, None]


class DaouVO(nn.Module):
    use_boundary = False
    loaded_from = None

    def __init__(self, num_classes=100, dropout=0.2):
        super().__init__()
        self.visual_frontend = Visual()
        self.tcn = nn.Sequential(*(ScaleBlock(512 if d == 1 else 768, d, dropout) for d in (1, 2, 4, 8)))
        self.tcn_output = nn.Linear(768, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.kaiming_normal_(self.tcn_output.weight, mode="fan_in")

    def forward(self, x, boundary=None, *, lengths=None):
        if boundary is not None:
            raise ValueError("VO takes video only")
        h = self.visual_frontend(x).transpose(1, 2)
        return self.tcn_output(temporal_mean(self.tcn(h), lengths))
