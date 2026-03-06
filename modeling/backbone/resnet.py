import math
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from modeling.sync_batchnorm.batchnorm import SynchronizedBatchNorm2d


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, BatchNorm=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               dilation=dilation, padding=dilation, bias=False)
        self.bn2 = BatchNorm(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = BatchNorm(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, output_stride, BatchNorm, pretrained=True, in_channels=3):
        self.inplanes = 64
        super(ResNet, self).__init__()
        blocks = [1, 2, 4]
        if output_stride == 16:
            strides = [1, 2, 2, 1]
            dilations = [1, 1, 1, 2]
        elif output_stride == 8:
            strides = [1, 2, 1, 1]
            dilations = [1, 1, 2, 4]
        else:
            raise NotImplementedError

        # Modules
        # 修改点 1: 使用 in_channels 参数，而不是硬编码的 3
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = BatchNorm(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], stride=strides[0], dilation=dilations[0],
                                       BatchNorm=BatchNorm)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=strides[1], dilation=dilations[1],
                                       BatchNorm=BatchNorm)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=strides[2], dilation=dilations[2],
                                       BatchNorm=BatchNorm)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=strides[3], dilation=dilations[3],
                                       BatchNorm=BatchNorm)

        self._init_weight()

        if pretrained:
            self._load_pretrained_model()

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1, BatchNorm=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                BatchNorm(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, dilation, downsample, BatchNorm))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation, BatchNorm=BatchNorm))

        return nn.Sequential(*layers)

    def forward(self, input):
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        low_level_feat = x
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x, low_level_feat

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, SynchronizedBatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _load_pretrained_model(self):
        # 使用 torchvision 的 ResNet101 预训练权重
        pretrain_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet101-5d3b4d8f.pth')
        model_dict = {}
        state_dict = self.state_dict()

        print(f"[Info] Loading pretrained ResNet weights...")
        for k, v in pretrain_dict.items():
            if k in state_dict:
                # 修改点 2: 检查形状是否匹配
                if state_dict[k].shape != v.shape:
                    # 如果是 conv1.weight 且通道数不一致 (例如 4 vs 3)
                    if k == 'conv1.weight' and state_dict[k].shape[1] != v.shape[1]:
                        print(f"[Warning] Adapting {k} from {v.shape} to {state_dict[k].shape} for 4-channel input.")

                        # v 的形状通常是 [64, 3, 7, 7]
                        # 我们现在的模型 conv1 需要 [64, 4, 7, 7]

                        # 1. 取出原有的 3 通道权重
                        original_weights = v

                        # 2. 计算这 3 个通道的均值，作为第 4 个通道的初始化
                        # dim=1 是通道维度
                        extra_channel = torch.mean(original_weights, dim=1, keepdim=True)

                        # 3. 拼接得到 4 通道权重
                        new_weights = torch.cat([original_weights, extra_channel], dim=1)

                        model_dict[k] = new_weights
                    else:
                        print(f"[Skip] Skipping layer {k} due to shape mismatch: {state_dict[k].shape} vs {v.shape}")
                else:
                    model_dict[k] = v

        state_dict.update(model_dict)
        self.load_state_dict(state_dict)


def ResNet101(output_stride, BatchNorm, pretrained=True, in_channels=3):
    """Constructs a ResNet-101 model.
    Args:
        output_stride (int): output_stride.
        BatchNorm (object): BatchNorm module.
        pretrained (bool): If True, returns a model pre-trained on ImageNet.
        in_channels (int): input channels (3 or 4).
    """
    model = ResNet(Bottleneck, [3, 4, 23, 3], output_stride, BatchNorm, pretrained=pretrained, in_channels=in_channels)
    return model


def ResNet50(output_stride, BatchNorm, pretrained=True, in_channels=3):
    """Constructs a ResNet-50 model.
    Args:
        output_stride (int): output_stride.
        BatchNorm (object): BatchNorm module.
        pretrained (bool): If True, returns a model pre-trained on ImageNet.
        in_channels (int): input channels (3 or 4).
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], output_stride, BatchNorm, pretrained=pretrained, in_channels=in_channels)
    return model


class ResNet3Stage(ResNet):
    def forward(self, input):
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        low_level_feat = x
        x = self.layer2(x)
        x = self.layer3(x)
        mid_level_feat = x
        x = self.layer4(x)

        # 返回 3 个特征层，解决 "expected 3, got 2" 的错误
        return x, mid_level_feat, low_level_feat


def ResNet101_3Stage(output_stride, BatchNorm, pretrained=True, in_channels=3):
    """
    Constructs a ResNet-101 model for Panoptic Segmentation (3-stage).
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        in_channels (int): input channels (3 or 4)
    """
    model = ResNet3Stage(
        Bottleneck,
        [3, 4, 23, 3],
        output_stride,
        BatchNorm,
        pretrained=pretrained,
        in_channels=in_channels,  # <--- 传递 in_channels
    )
    return model