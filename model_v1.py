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
        return

    def init_module(m):
        # MultiScaleBlock handles its own initialization
        if isinstance(m, MultiScaleBlock):
            m._initialize_weights()
            return

        # Normal initialization for other layers
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, mean=0.0, std=dev)

            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=dev)

            if m.bias is not None:
                nn.init.zeros_(m.bias)

        for child in m.children():
            init_module(child)

    init_module(model)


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
# 2.1. Multi-scale Ablation Configuration
# ============================================================
USE_BRANCH_RELU = True
USE_RESIDUAL_FUSION = True


class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.use_branch_relu = USE_BRANCH_RELU
        self.use_residual_fusion = USE_RESIDUAL_FUSION

        # Split channels across three receptive fields
        c1 = out_channels // 3
        c2 = out_channels // 3
        c3 = out_channels - c1 - c2

        # Branch activation
        def make_branch(out_ch, kernel_size):
            layers = [
                nn.Conv2d(
                    in_channels,
                    out_ch,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2
                )
            ]

            if self.use_branch_relu:
                layers.append(nn.ReLU(inplace=True))

            return nn.Sequential(*layers)

        # Multi-scale branches
        self.branch3 = make_branch(c1, 3)
        self.branch5 = make_branch(c2, 5)
        self.branch7 = make_branch(c3, 7)

        # Feature fusion
        self.fusion = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=1
        )

        # Optional residual projection
        if self.use_residual_fusion:
            self.shortcut = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1
            )

        self.relu = nn.ReLU(inplace=True)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_in',
                    nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Zero initialization for fusion branch
        # Only when residual fusion is enabled
        # if self.use_residual_fusion:
        #     nn.init.normal_(self.fusion.weight, mean=0.0, std=0.02)
        #     nn.init.zeros_(self.fusion.bias)

    def forward(self, x):
        # Multi-scale feature extraction
        f3 = self.branch3(x)
        f5 = self.branch5(x)
        f7 = self.branch7(x)

        # Concatenate multi-scale features
        multi = torch.cat((f3, f5, f7), dim=1)

        # Feature fusion
        fused = self.fusion(multi)

        # Optional residual fusion
        if self.use_residual_fusion:
            identity = self.shortcut(x)
            fused = fused + identity

        return self.relu(fused)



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
    ):
        super().__init__()

        self.pool = pool

        self.use_residual = use_residual
        self.use_multiscale = use_multiscale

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

        # ----------------------------------------------------
        # Stage 3: 128 -> 64
        # ----------------------------------------------------

        self.up3 = nn.Conv2d(128, 64, 3, padding=1)

        # ----------------------------------------------------
        # Stage 4: 64 -> 32
        # ----------------------------------------------------

        self.up4 = nn.Conv2d(64, 32, 1)

        # (da bo `use_skip` + skip2/skip3/skip4: 35,552 tham so bi dead
        #  vi use_skip=false -> grad=None, khong bao gio hoc duoc.)

        # ----------------------------------------------------
        # BatchNorm o TAIL (up2 / up3 / up4) - dat TRUOC ReLU
        # ----------------------------------------------------
        # Vi sao o day ma khong dat trong MultiScaleBlock:
        #   - Signal chet dan qua decoder (std 240 -> 20 -> 0.49 ->
        #     0.0023 -> 3.4e-07), gradient chi 8.3e-06 -> khong hoc duoc.
        #   - BN o tail giu activation quanh 1.0 -> gradient ~6.6e-03
        #     (gop ~800x), N_hat ve dung order of magnitude.
        #   - BN trong MultiScaleBlock lai SAI: no chuan hoa 240 -> 0.95
        #     = bo boost lon nhat con lai, output rot 0.021 -> 0.000.
        # Do bang probe_bn.py (forward+backward) + exp_relu.py (train that).
        self.bn2 = nn.BatchNorm2d(128)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(32)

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

        # KHONG co ReLU o output. ReLU cuoi tao "absorbing state":
        # khi toan bo pre-activation am -> output == 0 -> gradient qua
        # ReLU = 0 TUYET DOI cho MOI tham so -> Adam dong bang vin vien
        # (da chung minh: bias=-10 -> grad=0.000e+00, max|dw|=0;
        #  bo ReLU -> grad=20.24). Output vi the co the AM.
        self.output_layer = nn.Conv2d(32, 1, 1)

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

        x2 = self.bn2(x2)

        x2 = F.relu(x2, inplace=True)

        if self.use_residual:
            x2 = self.res2(x2)

        # Stage 3
        x3 = self.up3(self.upsample(x2))

        x3 = self.bn3(x3)

        x3 = F.relu(x3, inplace=True)

        if self.use_residual:
            x3 = self.res3(x3)

        # Stage 4
        x4 = self.up4(self.upsample(x3))

        x4 = self.bn4(x4)

        x4 = F.relu(x4, inplace=True)

        if self.use_residual:
            x4 = self.res4(x4)

        # Density map
        output = self.output_layer(x4)

        # For debug
        print(
            "Pred density:",
            "min", output.min().item(),
            "max", output.max().item(),
            "mean", output.mean().item(),
            "std", output.std().item(),
            "sum", output.sum().item(),
            "zero_ratio", (output == 0).float().mean().item()
        )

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
