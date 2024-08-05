""" Source: https://github.com/zhaoy376/Bridge-Attention"""

from torch import nn

# BA_module for the backbones of ResNet and ResNext


class BA_module_resnet(nn.Module):
    def __init__(self, pre_channels, cur_channel, reduction=16):
        super(BA_module_resnet, self).__init__()
        self.pre_fusions = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(pre_channel, cur_channel // reduction, bias=False),
                nn.BatchNorm1d(cur_channel // reduction)
            )
                for pre_channel in pre_channels]
        )

        self.cur_fusion = nn.Sequential(
            nn.Linear(cur_channel, cur_channel // reduction, bias=False),
            nn.BatchNorm1d(cur_channel // reduction)
        )

        self.generation = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Linear(cur_channel // reduction, cur_channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, pre_layers, cur_layer):
        b, cur_c, _, _ = cur_layer.size()

        pre_fusions = [self.pre_fusions[i](
            pre_layers[i].view(b, -1)) for i in range(len(pre_layers))]
        cur_fusion = self.cur_fusion(cur_layer.view(b, -1))
        fusion = cur_fusion + sum(pre_fusions)

        att_weights = self.generation(fusion).view(b, cur_c, 1, 1)

        return att_weights


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BABasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,
                 *, reduction=16):
        super(BABasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, 1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.ba = BA_module_resnet([planes], planes, reduction)
        self.downsample = downsample
        self.stride = stride
        self.feature_extraction = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        F1 = self.feature_extraction(out)

        out = self.conv2(out)
        out = self.bn2(out)
        F2 = self.feature_extraction(out)
        att = self.ba([F1], F2)
        out = out * att

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class BABottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,
                 *, reduction=16):
        super(BABottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.ba = BA_module_resnet([planes, planes], 4*planes, reduction)
        self.downsample = downsample
        self.stride = stride
        self.feature_extraction = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        F1 = self.feature_extraction(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        F2 = self.feature_extraction(out)

        out = self.conv3(out)
        out = self.bn3(out)
        F3 = self.feature_extraction(out)
        att = self.ba([F1, F2], F3)
        out = out * att

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
