import torch
import torch.nn as nn


class CameraEncoder(nn.Module):
    """Camera模态编码器：2D CNN处理图像。

    输入: (B, 3, H, W)
    输出: (B, 512) 或 spatial特征 (B, 128, H/4, W/4) 当 return_spatial=True
    """
    def __init__(self, in_c=3, out_c=64, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 512, 512]
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_c), nn.ReLU(), nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_c, out_c * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_c * 2), nn.ReLU())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(out_c * 2, hidden_dims[0])

    def forward(self, x, return_spatial=False):
        if x is None:
            return None
        x = self.conv1(x)   # (B, 64, H/4, W/4)
        spatial = self.conv2(x)  # (B, 128, H/4, W/4)
        if return_spatial:
            return spatial
        x = self.avgpool(spatial)
        x = x.flatten(1)
        x = self.fc(x)
        return x


class LidarEncoder(nn.Module):
    """LiDAR模态编码器：处理点云。

    输入: (B, N, 4) 其中4为(x,y,z,intensity)
    输出: (B, 512)
    """
    def __init__(self, in_channels=4, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 512, 512]
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU())
        self.fc = nn.Linear(256, hidden_dims[0])

    def forward(self, x):
        if x is None:
            return None
        # x: (B, N, 4) -> 对每个点应用MLP -> max pooling
        x = self.mlp(x)  # (B, N, 256)
        x = x.max(dim=1)[0]  # (B, 256)
        x = self.fc(x)  # (B, 512)
        return x


class RadarEncoder(nn.Module):
    """RADAR模态编码器：与LiDAR结构相同但独立参数。

    输入: (B, N, 4)
    输出: (B, 512)
    """
    def __init__(self, in_channels=4, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 512, 512]
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU())
        self.fc = nn.Linear(128, hidden_dims[0])

    def forward(self, x):
        if x is None:
            return None
        x = self.mlp(x)
        x = x.max(dim=1)[0]
        x = self.fc(x)
        return x
