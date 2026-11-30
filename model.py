import torch, torchvision
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F


class Resnet50FPN(nn.Module):
    def __init__(self):
        super(Resnet50FPN, self).__init__()
        self.resnet = torchvision.models.resnet50(pretrained=True)
        children = list(self.resnet.children())
        self.conv1 = nn.Sequential(*children[:4])
        self.conv2 = children[4]
        self.conv3 = children[5]
        self.conv4 = children[6]

    def forward(self, im_data):
        feat = OrderedDict()
        feat_map = self.conv1(im_data)
        feat_map = self.conv2(feat_map)
        feat_map3 = self.conv3(feat_map)
        feat_map4 = self.conv4(feat_map3)
        feat['map3'] = feat_map3
        feat['map4'] = feat_map4
        return feat


class DensityRegressor(nn.Module):
    def __init__(self, input_channels, pool='mean'):
        super(DensityRegressor, self).__init__()
        self.pool = pool
        self.regressor = nn.Sequential(
            nn.Conv2d(input_channels, 196, 7, padding=3),
            nn.ReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(196, 128, 5, padding=2),
            nn.ReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(64, 32, 1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1),
            nn.ReLU(),
        )

    def forward(self, im):
        num_sample = im.shape[0]
        if num_sample == 1:
            output = self.regressor(im.squeeze(0))
            if self.pool == 'mean':
                output = torch.mean(output, dim=(0), keepdim=True)
                return output
            elif self.pool == 'max':
                output, _ = torch.max(output, 0, keepdim=True)
                return output
        else:
            for i in range(0, num_sample):
                output = self.regressor(im[i])
                if self.pool == 'mean':
                    output = torch.mean(output, dim=(0), keepdim=True)
                elif self.pool == 'max':
                    output, _ = torch.max(output, 0, keepdim=True)
                if i == 0:
                    Output = output
                else:
                    Output = torch.cat((Output, output), dim=0)
            return Output


def weights_normal_init(model, dev=0.01):
    if isinstance(model, list):
        for m in model:
            weights_normal_init(m, dev)
    else:
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data.normal_(0.0, dev)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0.0, dev)


def weights_xavier_init(m):
    if isinstance(m, nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain('relu'))
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)

# Enhance Density Regressor

# ============================================================
# 1. Residual Block
# ============================================================

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.block(x)
        return self.relu(out + identity)


# ============================================================
# 2. Multi-scale Convolution Block
# ============================================================

class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        # Split output channels across 3 branches
        c1 = out_channels // 3
        c2 = out_channels // 3
        c3 = out_channels - c1 - c2

        self.branch3 = nn.Conv2d(
            in_channels, c1, kernel_size=3, padding=1
        )

        self.branch5 = nn.Conv2d(
            in_channels, c2, kernel_size=5, padding=2
        )

        self.branch7 = nn.Conv2d(
            in_channels, c3, kernel_size=7, padding=3
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        f3 = self.branch3(x)
        f5 = self.branch5(x)
        f7 = self.branch7(x)

        out = torch.cat((f3, f5, f7), dim=1)

        return self.fusion(out)


# ============================================================
# 3. Enhanced Density Regressor
# ============================================================

class DensityRegressorEnhance(nn.Module):

    def __init__(
        self,
        input_channels,
        pool='mean',
        use_residual=False,
        use_multiscale=False,
        use_skip=False,
    ):
        super().__init__()

        self.pool = pool

        self.use_residual = use_residual
        self.use_multiscale = use_multiscale
        self.use_skip = use_skip

        # ----------------------------------------------------
        # Stage 1: Feature extraction
        # ----------------------------------------------------

        if use_multiscale:
            self.stage1 = MultiScaleBlock(
                input_channels, 196
            )
        else:
            self.stage1 = nn.Sequential(
                nn.Conv2d(input_channels, 196, 7, padding=3),
                nn.ReLU(inplace=True)
            )

        # ----------------------------------------------------
        # Stage 2: 196 -> 128
        # ----------------------------------------------------

        self.up2 = nn.Conv2d(196, 128, 5, padding=2)

        self.skip2 = nn.Conv2d(196, 128, 1)

        # ----------------------------------------------------
        # Stage 3: 128 -> 64
        # ----------------------------------------------------

        self.up3 = nn.Conv2d(128, 64, 3, padding=1)

        self.skip3 = nn.Conv2d(128, 64, 1)

        # ----------------------------------------------------
        # Stage 4: 64 -> 32
        # ----------------------------------------------------

        self.up4 = nn.Conv2d(64, 32, 1)

        self.skip4 = nn.Conv2d(64, 32, 1)

        # ----------------------------------------------------
        # Optional residual blocks
        # ----------------------------------------------------

        if use_residual:
            self.res1 = ResidualBlock(196)
            self.res2 = ResidualBlock(128)
            self.res3 = ResidualBlock(64)
            self.res4 = ResidualBlock(32)

        # ----------------------------------------------------
        # Density prediction head
        # ----------------------------------------------------

        self.output_layer = nn.Sequential(
            nn.Conv2d(32, 1, 1),
            nn.ReLU(inplace=True)
        )

    # ========================================================
    # Upsampling
    # ========================================================

    @staticmethod
    def upsample(x):
        return F.interpolate(
            x,
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )

    # ========================================================
    # Decoder
    # ========================================================

    def forward_single(self, x):

        # Stage 1
        x1 = self.stage1(x)

        if self.use_residual:
            x1 = self.res1(x1)

        # Stage 2
        x2 = self.up2(self.upsample(x1))

        if self.use_skip:
            skip = self.skip2(self.upsample(x1))
            x2 = x2 + skip

        x2 = F.relu(x2, inplace=True)

        if self.use_residual:
            x2 = self.res2(x2)

        # Stage 3
        x3 = self.up3(self.upsample(x2))

        if self.use_skip:
            skip = self.skip3(self.upsample(x2))
            x3 = x3 + skip

        x3 = F.relu(x3, inplace=True)

        if self.use_residual:
            x3 = self.res3(x3)

        # Stage 4
        x4 = self.up4(self.upsample(x3))

        if self.use_skip:
            skip = self.skip4(self.upsample(x3))
            x4 = x4 + skip

        x4 = F.relu(x4, inplace=True)

        if self.use_residual:
            x4 = self.res4(x4)

        # Density map
        output = self.output_layer(x4)

        return output

    # ========================================================
    # Pooling across 20 kernel predictions
    # ========================================================

    def aggregate(self, output):

        if self.pool == 'mean':
            return torch.mean(output, dim=0, keepdim=True)

        elif self.pool == 'max':
            return torch.max(
                output, dim=0, keepdim=True
            )[0]

        else:
            raise ValueError(
                f"Unsupported pooling method: {self.pool}"
            )

    # ========================================================
    # Main forward
    # ========================================================

    def forward(self, im):

        num_sample = im.shape[0]

        if num_sample == 1:

            # [20, 10, H, W]
            output = self.forward_single(im.squeeze(0))

            # [1, 1, H*8, W*8]
            return self.aggregate(output)

        outputs = []

        for i in range(num_sample):

            # [20, 10, H, W]
            output = self.forward_single(im[i])

            # [1, 1, H*8, W*8]
            output = self.aggregate(output)

            outputs.append(output)

        return torch.cat(outputs, dim=0)
