from typing import Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial

from .attention import ChannelAttention

## upsample tensor 'src' to have the same spatial size with tensor 'tar'
def _upsample_like(src, tar):
    src = F.upsample(src, size=tar.shape[2:], mode='bilinear')
    return src


class REBNDSCONV(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, dirate=1):
        super(REBNDSCONV, self).__init__()
        self.conv_s1 = DepthwiseSeparableConvolution(in_ch, out_ch, 3, padding=1 * dirate, dilation=1 * dirate)
        # self.conv_s1 = nn.Conv2d(in_ch,out_ch,3,padding=1*dirate,dilation=1*dirate)
        self.bn_s1 = nn.BatchNorm2d(out_ch)
        self.relu_s1 = nn.ReLU(inplace=True)

    def forward(self, x):
        hx = x
        xout = self.relu_s1(self.bn_s1(self.conv_s1(hx)))
        return xout


class DepthwiseSeparableConvolution(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dilation=1, bias=True):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_ch,
            dilation=dilation,
            bias=bias
        )
        self.pointwise_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=bias
        )

    def forward(self, x):
        out = self.depthwise_conv(x)
        out = self.pointwise_conv(out)
        return out


class SwishImplementation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i):
        result = i * torch.sigmoid(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        i = ctx.saved_variables[0]
        sigmoid_i = torch.sigmoid(i)
        return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))


class MemoryEfficientSwish(nn.Module):
    def forward(self, x):
        return SwishImplementation.apply(x)


def drop_connect(inputs, p, training):
    """ Drop connect. """
    if not training: return inputs
    batch_size = inputs.shape[0]
    keep_prob = 1 - p
    random_tensor = keep_prob
    random_tensor += torch.rand([batch_size, 1, 1, 1], dtype=inputs.dtype, device=inputs.device)
    binary_tensor = torch.floor(random_tensor)
    output = inputs / keep_prob * binary_tensor
    return output


def get_same_padding_conv2d(image_size=None):
    return partial(Conv2dStaticSamePadding, image_size=image_size)


def get_width_and_height_from_size(x):
    """ Obtains width and height from a int or tuple """
    if isinstance(x, int): return x, x
    if isinstance(x, list) or isinstance(x, tuple):
        return x
    else:
        raise TypeError()


def calculate_output_image_size(input_image_size, stride):
    """
    计算出 Conv2dSamePadding with a stride.
    """
    if input_image_size is None: return None
    image_height, image_width = get_width_and_height_from_size(input_image_size)
    stride = stride if isinstance(stride, int) else stride[0]
    image_height = int(math.ceil(image_height / stride))
    image_width = int(math.ceil(image_width / stride))
    return [image_height, image_width]


class Conv2dStaticSamePadding(nn.Conv2d):
    """ 2D Convolutions like TensorFlow, for a fixed image size"""

    def __init__(self, in_channels, out_channels, kernel_size, image_size=None, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size, **kwargs)
        self.stride = self.stride if len(self.stride) == 2 else [self.stride[0]] * 2

        # Calculate padding based on image size and save it
        assert image_size is not None
        ih, iw = (image_size, image_size) if isinstance(image_size, int) else image_size
        kh, kw = self.weight.size()[-2:]
        sh, sw = self.stride
        oh, ow = math.ceil(ih / sh), math.ceil(iw / sw)
        pad_h = max((oh - 1) * self.stride[0] + (kh - 1) * self.dilation[0] + 1 - ih, 0)
        pad_w = max((ow - 1) * self.stride[1] + (kw - 1) * self.dilation[1] + 1 - iw, 0)
        if pad_h > 0 or pad_w > 0:
            self.static_padding = nn.ZeroPad2d((pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        else:
            self.static_padding = Identity()

    def forward(self, x):
        x = self.static_padding(x)
        x = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return x


class Identity(nn.Module):
    def __init__(self, ):
        super(Identity, self).__init__()

    def forward(self, input):
        return input


# MBC
class MBConvBlock(nn.Module):
    '''
    MBConv块实现
    使用扩展卷积（Expand Convolution）、深度卷积（Depthwise Convolution）以及Squeeze-and-Excitation机制。
    适用于EfficientNet等轻量级网络。
    '''

    def __init__(self, ksize, input_filters, output_filters, expand_ratio=1, stride=1, image_size=288):
        super().__init__()
        # 批归一化参数：动量和偏差
        self._bn_mom = 0.1
        self._bn_eps = 0.01
        self._se_ratio = 0.25  # Squeeze and Excitation模块的压缩比例
        self._input_filters = input_filters  # 输入通道数
        self._output_filters = output_filters  # 输出通道数
        self._expand_ratio = expand_ratio  # 扩展比例
        self._kernel_size = ksize  # 卷积核大小
        self._stride = stride  # 步长

        inp = self._input_filters  # 原始输入通道数
        oup = self._input_filters * self._expand_ratio  # 扩展后的通道数
        if self._expand_ratio != 1:  # 如果扩展比例不为1，则需要添加扩展卷积
            Conv2d = get_same_padding_conv2d(image_size=image_size)  # 获取带有padding的卷积
            # 1x1卷积扩展通道数
            self._expand_conv = Conv2d(in_channels=inp, out_channels=oup, kernel_size=1, bias=True)
            # 扩展后的批归一化
            self._bn0 = nn.BatchNorm2d(num_features=oup, momentum=self._bn_mom, eps=self._bn_eps)

        # 深度卷积
        k = self._kernel_size  # 卷积核大小
        s = self._stride  # 步长
        Conv2d = get_same_padding_conv2d(image_size=image_size)  # 使用适当的padding
        # 深度卷积（组数与通道数相等）
        self._depthwise_conv = Conv2d(
            in_channels=oup, out_channels=oup, groups=oup,
            kernel_size=k, stride=s, bias=True)
        # 深度卷积后的批归一化
        self._bn1 = nn.BatchNorm2d(num_features=oup, momentum=self._bn_mom, eps=self._bn_eps)
        # 更新图像大小，适应步长后的特征图尺寸
        image_size = calculate_output_image_size(image_size, s)

        # Squeeze and Excitation模块
        Conv2d = get_same_padding_conv2d(image_size=(1, 1))  # 适配1x1卷积
        num_squeezed_channels = max(1, int(self._input_filters * self._se_ratio))  # 压缩通道数
        # 压缩阶段
        self._se_reduce = Conv2d(in_channels=oup, out_channels=num_squeezed_channels, kernel_size=1)
        # 扩展阶段
        self._se_expand = Conv2d(in_channels=num_squeezed_channels, out_channels=oup, kernel_size=1)

        # 输出投影卷积
        final_oup = self._output_filters  # 最终输出通道数
        Conv2d = get_same_padding_conv2d(image_size=image_size)  # 再次获取适当的padding
        # 1x1投影卷积，减少通道数
        self._project_conv = Conv2d(in_channels=oup, out_channels=final_oup, kernel_size=1, bias=True)
        # 批归一化
        self._bn2 = nn.BatchNorm2d(num_features=final_oup, momentum=self._bn_mom, eps=self._bn_eps)
        # Swish激活函数
        self._swish = MemoryEfficientSwish()

    def forward(self, inputs, drop_connect_rate=None):
        """
        前向传播函数
        参数:
        - inputs: 输入张量
        - drop_connect_rate: DropConnect的丢弃率，用于随机丢弃连接
        返回:- 当前MBConv块的输出
        """
        # 初始化输入
        x = inputs

        # 如果扩展比例不为1，进行扩展卷积
        if self._expand_ratio != 1:
            expand = self._expand_conv(inputs)  # 扩展卷积
            bn0 = self._bn0(expand)  # 批归一化
            x = self._swish(bn0)  # Swish激活

        # 深度卷积操作
        depthwise = self._depthwise_conv(x)  # 深度卷积
        bn1 = self._bn1(depthwise)  # 批归一化
        x = self._swish(bn1)  # Swish激活

        # Squeeze and Excitation模块
        x_squeezed = F.adaptive_avg_pool2d(x, 1)  # 全局平均池化，压缩空间维度到1x1
        x_squeezed = self._se_reduce(x_squeezed)  # 压缩通道数
        x_squeezed = self._swish(x_squeezed)  # Swish激活
        x_squeezed = self._se_expand(x_squeezed)  # 恢复通道数
        x = torch.sigmoid(x_squeezed) * x  # 通道间加权

        # 投影卷积
        x = self._bn2(self._project_conv(x))  # 投影卷积+批归一化

        # 残差连接（Skip Connection）和DropConnect
        input_filters, output_filters = self._input_filters, self._output_filters
        if self._stride == 1 and input_filters == output_filters:  # 如果满足条件，添加残差连接
            if drop_connect_rate:  # 如果设置了DropConnect，随机丢弃一些连接
                x = drop_connect(x, p=drop_connect_rate, training=self.training)
            x = x + inputs  # 残差连接
        return x


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()

        padding = kernel_size // 2 if dilation == 1 else dilation
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=True)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DSConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()

        padding = kernel_size // 2 if dilation == 1 else dilation
        # self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.conv = DepthwiseSeparableConvolution(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation,
                                                  bias=True)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DownConvBNReLU(ConvBNReLU):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, flag: bool = True):
        super().__init__(in_ch, out_ch, kernel_size, dilation)
        self.down_flag = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.down_flag:
            x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

        return self.relu(self.bn(self.conv(x)))


class UpConvBNReLU(ConvBNReLU):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, flag: bool = True):
        super().__init__(in_ch, out_ch, kernel_size, dilation)
        self.up_flag = flag

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if self.up_flag:
            x1 = F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=False)
        return self.relu(self.bn(self.conv(torch.cat([x1, x2], dim=1))))


##########一级子模块#############
class DSRSU(nn.Module):
    """
    DSRSU (Depthwise Separable Recursive U-Net) 是一种递归结构，
    结合深度可分离卷积和多尺度特征提取，适用于轻量化和多尺度任务。
    """

    def __init__(self, height: int, in_ch: int, mid_ch: int, out_ch: int):
        """
        初始化 DSRSU 模块。
        :param height: 模块的层数，至少为 2。
        :param in_ch: 输入通道数。
        :param mid_ch: 中间特征通道数。
        :param out_ch: 输出通道数。
        """
        super().__init__()

        # 确保层数（height）大于等于 2
        assert height >= 2

        # 输入特征的初步卷积，通道数从 in_ch 转为 out_ch
        self.conv_in = DSConvBNReLU(in_ch, out_ch)

        # 编码阶段：特征逐步下采样
        encode_list = [DownConvBNReLU(out_ch, mid_ch, flag=False)]  # 第一层下采样，flag=False 禁用特殊模式
        # 解码阶段：特征逐步上采样
        decode_list = [UpConvBNReLU(mid_ch * 2, mid_ch, flag=False)]  # 解码起始层，上采样时与编码输出拼接

        # 构建中间的编码和解码层
        for i in range(height - 2):
            # 编码：将特征通道保持为 mid_ch，添加普通卷积层
            encode_list.append(DownConvBNReLU(mid_ch, mid_ch))
            # 解码：恢复通道到 mid_ch，最后一层恢复到 out_ch
            decode_list.append(UpConvBNReLU(mid_ch * 2, mid_ch if i < height - 3 else out_ch))

        # 最后一层编码：空洞卷积以扩大感受野
        encode_list.append(DSConvBNReLU(mid_ch, mid_ch, dilation=2))

        # 转换为可被训练的模块列表
        self.encode_modules = nn.ModuleList(encode_list)
        self.decode_modules = nn.ModuleList(decode_list)




    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        执行前向传播。
        :param x: 输入张量，形状为 (batch_size, in_ch, H, W)。
        :return: 输出张量，形状为 (batch_size, out_ch, H, W)。
        """
        # 初步卷积处理，特征通道数从 in_ch 转为 out_ch
        x_in = self.conv_in(x)

        # 编码阶段
        x = x_in
        encode_outputs = []  # 用于存储每一层的编码输出
        for m in self.encode_modules:
            x = m(x)  # 依次通过每个编码模块
            encode_outputs.append(x)  # 保存每一层的输出

        # 解码阶段
        x = encode_outputs.pop()  # 获取最深层的编码特征
        for m in self.decode_modules:
            x2 = encode_outputs.pop()  # 从存储的编码特征中获取对应层的特征
            x = m(x, x2)  # 解码模块融合编码和解码特征

        # 残差连接：将解码输出与输入特征直接相加
        return x + x_in


##########一级子模块#############
class DSRSU4F(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        self.conv_in = DSConvBNReLU(in_ch, out_ch)
        self.encode_modules = nn.ModuleList([DSConvBNReLU(out_ch, mid_ch),
                                             DSConvBNReLU(mid_ch, mid_ch, dilation=2),
                                             DSConvBNReLU(mid_ch, mid_ch, dilation=4),
                                             DSConvBNReLU(mid_ch, mid_ch, dilation=8)])

        self.decode_modules = nn.ModuleList([DSConvBNReLU(mid_ch * 2, mid_ch, dilation=4),
                                             DSConvBNReLU(mid_ch * 2, mid_ch, dilation=2),
                                             DSConvBNReLU(mid_ch * 2, out_ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.conv_in(x)

        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)

        x = encode_outputs.pop()
        for m in self.decode_modules:
            x2 = encode_outputs.pop()
            x = m(torch.cat([x, x2], dim=1))

        return x + x_in


#######U^2net of zyd ###########
class MBCU2NET(nn.Module):
    """
    MBCU2NET 是基于 U^2-Net 的改进模型，使用了 DSRSU 和 DSRSU4F 模块，
    结合多尺度特征提取和辅助边输出，用于图像分割或其他密集预测任务。
    """
    def __init__(self, cfg: dict, out_ch: int = 1):
        """
        初始化 MBCU2NET 模型。
        :param cfg: 模型的编码器和解码器配置字典，包含 "encode" 和 "decode"。
        :param out_ch: 输出通道数，通常为 1（如单通道分割）。
        """
        super().__init__()

        # 确保配置包含编码器和解码器部分
        assert "encode" in cfg
        assert "decode" in cfg

        # 编码器的层数
        self.encode_num = len(cfg["encode"])

        # 初始化编码器和辅助边输出模块列表
        encode_list = []
        side_list = []

        # 构建编码器模块
        for c in cfg["encode"]:
            assert len(c) == 6  # 确保每个配置有 6 个参数
            # 根据配置选择 DSRSU 或 DSRSU4F 模块
            encode_list.append(DSRSU(*c[:4]) if c[4] is False else DSRSU4F(*c[1:4]))
            # 如果需要生成辅助边输出，则添加对应的卷积模块
            if c[5] is True:
                side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
        self.encode_modules = nn.ModuleList(encode_list)  # 编码器模块列表

        # 初始化解码器模块列表
        decode_list = []
        for i, c in enumerate(cfg["decode"]):
            assert len(c) == 6  # 确保每个配置有 6 个参数
            # 根据配置选择 DSRSU 或 DSRSU4F 模块
            decode_list.append(DSRSU(*c[:4]) if c[4] is False else DSRSU4F(*c[1:4]))
            # 如果需要生成辅助边输出，则添加对应的卷积模块
            if c[5] is True:
                side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
        self.decode_modules = nn.ModuleList(decode_list)  # 解码器模块列表
        self.side_modules = nn.ModuleList(side_list)  # 辅助边输出模块列表

        #初始注意力机制
        self.ChannelAttention = ChannelAttention(1)

        # 最终输出卷积，融合所有辅助边输出
        self.out_conv = nn.Conv2d(self.encode_num * out_ch, out_ch, kernel_size=1)




    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        执行前向传播。
        :param x: 输入图像张量，形状为 (batch_size, in_channels, height, width)。
        :return: 训练时返回主输出和所有辅助边输出；测试时返回主输出。
        """
        # 获取输入张量的高宽
        _, _, h, w = x.shape
        hx = x

        # 编码阶段：逐层提取特征
        encode_outputs = []  # 存储每层编码器的输出
        for i, m in enumerate(self.encode_modules):
            x = m(x)  # 通过编码器模块
            encode_outputs.append(x)  # 保存当前层输出
            # 如果不是最后一层，进行下采样（池化）
            if i != self.encode_num - 1:
                x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

        # 解码阶段：逐层恢复特征
        x = encode_outputs.pop()  # 获取最深层的特征
        decode_outputs = [x]  # 初始化解码器输出列表
        for m in self.decode_modules:
            x2 = encode_outputs.pop()  # 获取对应编码器层的特征
            # 上采样到对应编码器特征的分辨率
            x = F.interpolate(x, size=x2.shape[2:], mode='bilinear', align_corners=False)
            # 解码器模块融合编码和解码特征
            x = m(torch.cat([x, x2], dim=1))
            decode_outputs.insert(0, x)  # 保存当前解码层输出

        # 辅助边输出：逐层生成输出并上采样到原始分辨率
        side_outputs = []
        for m in self.side_modules:
            x = decode_outputs.pop()  # 获取对应解码层输出

            # 通过辅助输出模块生成输出，并上采样到输入图像分辨率
            x = F.interpolate(m(x), size=[h, w], mode='bilinear', align_corners=False)

            # 加入三头注意力机制
            x = self.ChannelAttention(x)
            side_outputs.insert(0, x)  # 保存辅助边输出

        # 主输出：融合所有辅助边输出
        x = self.out_conv(torch.cat(side_outputs, dim=1))

        # # #在这里加入注意力机制
        # x = self.ChannelAttention(x)

        if self.training:
            # 训练时返回主输出和所有辅助边输出（不使用激活函数以便计算损失）
            return [x] + side_outputs
        else:
            # 测试时返回主输出，使用 sigmoid 激活函数
            return torch.sigmoid(x)


class RSU(nn.Module):
    def __init__(self, height: int, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()

        assert height >= 2
        self.conv_in = ConvBNReLU(in_ch, out_ch)

        encode_list = [DownConvBNReLU(out_ch, mid_ch, flag=False)]
        decode_list = [UpConvBNReLU(mid_ch * 2, mid_ch, flag=False)]
        for i in range(height - 2):
            encode_list.append(DownConvBNReLU(mid_ch, mid_ch))
            decode_list.append(UpConvBNReLU(mid_ch * 2, mid_ch if i < height - 3 else out_ch))

        encode_list.append(ConvBNReLU(mid_ch, mid_ch, dilation=2))
        self.encode_modules = nn.ModuleList(encode_list)
        self.decode_modules = nn.ModuleList(decode_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.conv_in(x)

        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)

        x = encode_outputs.pop()
        for m in self.decode_modules:
            x2 = encode_outputs.pop()
            x = m(x, x2)

        return x + x_in

class RSU4F(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        self.conv_in = ConvBNReLU(in_ch, out_ch)
        self.encode_modules = nn.ModuleList([ConvBNReLU(out_ch, mid_ch),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=2),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=4),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=8)])

        self.decode_modules = nn.ModuleList([ConvBNReLU(mid_ch * 2, mid_ch, dilation=4),
                                             ConvBNReLU(mid_ch * 2, mid_ch, dilation=2),
                                             ConvBNReLU(mid_ch * 2, out_ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.conv_in(x)

        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)

        x = encode_outputs.pop()
        for m in self.decode_modules:
            x2 = encode_outputs.pop()
            x = m(torch.cat([x, x2], dim=1))

        return x + x_in




class U2Net(nn.Module):
    def __init__(self, cfg: dict, out_ch: int = 1):
        super().__init__()
        assert "encode" in cfg
        assert "decode" in cfg
        self.encode_num = len(cfg["encode"])

        encode_list = []
        side_list = []
        for c in cfg["encode"]:
            # c: [height, in_ch, mid_ch, out_ch, RSU4F, side]
            assert len(c) == 6
            encode_list.append(RSU(*c[:4]) if c[4] is False else RSU4F(*c[1:4]))

            if c[5] is True:
                side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
        self.encode_modules = nn.ModuleList(encode_list)

        decode_list = []
        for c in cfg["decode"]:
            # c: [height, in_ch, mid_ch, out_ch, RSU4F, side]
            assert len(c) == 6
            decode_list.append(RSU(*c[:4]) if c[4] is False else RSU4F(*c[1:4]))

            if c[5] is True:
                side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
        self.decode_modules = nn.ModuleList(decode_list)
        self.side_modules = nn.ModuleList(side_list)
        self.out_conv = nn.Conv2d(self.encode_num * out_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        _, _, h, w = x.shape

        # collect encode outputs
        encode_outputs = []
        for i, m in enumerate(self.encode_modules):
            x = m(x)
            encode_outputs.append(x)
            if i != self.encode_num - 1:
                x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

        # collect decode outputs
        x = encode_outputs.pop()
        decode_outputs = [x]
        for m in self.decode_modules:
            x2 = encode_outputs.pop()
            x = F.interpolate(x, size=x2.shape[2:], mode='bilinear', align_corners=False)
            x = m(torch.cat([x, x2], dim=1))
            decode_outputs.insert(0, x)

        # collect side outputs
        side_outputs = []
        for m in self.side_modules:
            x = decode_outputs.pop()
            x = F.interpolate(m(x), size=[h, w], mode='bilinear', align_corners=False)
            side_outputs.insert(0, x)

        x = self.out_conv(torch.cat(side_outputs, dim=1))

        if self.training:
            # do not use torch.sigmoid for amp safe
            return [x] + side_outputs
        else:
            return torch.sigmoid(x)


def MBCu2net_full(out_ch: int = 1):
    cfg = {
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "encode": [[7, 3, 32, 64, False, False],  # En1
                   [6, 64, 32, 128, False, False],  # En2
                   [5, 128, 64, 256, False, False],  # En3
                   [4, 256, 128, 512, False, False],  # En4
                   [4, 512, 256, 512, True, False],  # En5
                   [4, 512, 256, 512, True, True]],  # En6
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "decode": [[4, 1024, 256, 512, True, True],  # De5
                   [4, 1024, 128, 256, False, True],  # De4
                   [5, 512, 64, 128, False, True],  # De3
                   [6, 256, 32, 64, False, True],  # De2
                   [7, 128, 16, 64, False, True]]  # De1
    }

    return MBCU2NET(cfg, out_ch)


def MBCu2net_lite(out_ch: int = 1):
    cfg = {
        # 参数用Unet类型，输入通道，中间通道，输出通道，  RSU4F, side
        "encode": [[7, 3, 16, 64, False, False],  # En1 DSRSU-7
                   [6, 64, 16, 64, False, False],  # En2 DSRSU-6
                   [5, 64, 16, 64, False, False],  # En3  DSRSU-5
                   [4, 64, 16, 64, False, False],  # En4   DSRSU-4
                   [4, 64, 16, 64, True, False],  # En5   DSRSU-4
                   [4, 64, 16, 64, True, True]],  # En6   DSRSU-4
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "decode": [[4, 128, 16, 64, True, True],  # De5   DSRSU-4
                   [4, 128, 16, 64, False, True],  # De4   DSRSU-4
                   [5, 128, 16, 64, False, True],  # De3 DSRSU-5
                   [6, 128, 16, 64, False, True],  # De2 DSRSU-6
                   [7, 128, 16, 64, False, True]]  # De1 DSRSU-7
    }

    return MBCU2NET(cfg, out_ch)


# 采样次数高
def u2net_full(out_ch: int = 1):
    cfg = {
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "encode": [[7, 3, 32, 64, False, False],  # En1
                   [6, 64, 32, 128, False, False],  # En2
                   [5, 128, 64, 256, False, False],  # En3
                   [4, 256, 128, 512, False, False],  # En4
                   [4, 512, 256, 512, True, False],  # En5
                   [4, 512, 256, 512, True, True]],  # En6
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "decode": [[4, 1024, 256, 512, True, True],  # De5
                   [4, 1024, 128, 256, False, True],  # De4
                   [5, 512, 64, 128, False, True],  # De3
                   [6, 256, 32, 64, False, True],  # De2
                   [7, 128, 16, 64, False, True]]  # De1
    }

    return U2Net(cfg, out_ch)


# 采样次数低
def u2net_lite(out_ch: int = 1):
    cfg = {
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "encode": [[7, 3, 16, 64, False, False],  # En1
                   [6, 64, 16, 64, False, False],  # En2
                   [5, 64, 16, 64, False, False],  # En3
                   [4, 64, 16, 64, False, False],  # En4
                   [4, 64, 16, 64, True, False],  # En5
                   [4, 64, 16, 64, True, True]],  # En6
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "decode": [[4, 128, 16, 64, True, True],  # De5
                   [4, 128, 16, 64, False, True],  # De4
                   [5, 128, 16, 64, False, True],  # De3
                   [6, 128, 16, 64, False, True],  # De2
                   [7, 128, 16, 64, False, True]]  # De1
    }

    return U2Net(cfg, out_ch)


def convert_onnx(m, save_path):
    m.eval()
    x = torch.rand(1, 3, 288, 288, requires_grad=True)

    # export the model
    torch.onnx.export(m,  # model being run
                      x,  # model input (or a tuple for multiple inputs)
                      save_path,  # where to save the model (can be a file or file-like object)
                      export_params=True,
                      opset_version=11)


if __name__ == '__main__':
    # n_m = RSU(height=7, in_ch=3, mid_ch=12, out_ch=3)
    # convert_onnx(n_m, "RSU7.onnx")
    #
    # n_m = RSU4F(in_ch=3, mid_ch=12, out_ch=3)
    # convert_onnx(n_m, "RSU4F.onnx")

    u2net = u2net_full()
    convert_onnx(u2net, "u2net_full.onnx")