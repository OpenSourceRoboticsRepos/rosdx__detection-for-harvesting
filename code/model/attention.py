import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        Channel Attention 模块，动态计算通道注意力。
        :param in_channels: 输入通道数。
        :param reduction: 通道数的缩减比例。
        """
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc1(y)
        y = F.relu(y, inplace=True)
        y = self.fc2(y)
        y = torch.sigmoid(y).view(b, c, 1, 1)
        return x * y.expand_as(x)



class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size // 2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        return x * self.sigmoid(y)


class PixelAttention(nn.Module):
    def __init__(self, in_channels):
        super(PixelAttention, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.conv(x)
        return x * self.sigmoid(y)


class TripleAttention(nn.Module):
    def __init__(self, in_channels, reduction=16, spatial_kernel_size=7):
        super(TripleAttention, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel_size)
        self.pixel_attention = PixelAttention(in_channels)

    def forward(self, x):
        x_ca = self.channel_attention(x)
        x_sa = self.spatial_attention(x)
        x_pa = self.pixel_attention(x)
        # Combine the three attention mechanisms
        out = x_ca + x_sa + x_pa
        return out


# Example usage:
if __name__ == "__main__":
    input_tensor = torch.randn(8, 64, 32, 32)  # Batch size = 8, Channels = 64, Height = 32, Width = 32

    model = ChannelAttention(64)
    output_tensor = model(input_tensor)
    print(output_tensor.shape)  # Should be the same shape as input: [8, 64, 32, 32]
