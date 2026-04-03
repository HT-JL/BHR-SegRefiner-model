import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from .common import ResidualBlockWithSE


class SegRefinerLoss(nn.Module):
    def __init__(self, alpha=5.0):
        super().__init__()
        self.alpha = alpha
        self.bce_loss = nn.BCEWithLogitsLoss()

    def gradient_loss(self, pred, target):
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32, device=pred.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32, device=pred.device).view(1, 1, 3, 3)

        b, c, _, _ = pred.shape
        sobel_x = sobel_x.repeat(c, 1, 1, 1)
        sobel_y = sobel_y.repeat(c, 1, 1, 1)

        grad_pred_x = F.conv2d(pred, sobel_x, padding=1, groups=c)
        grad_pred_y = F.conv2d(pred, sobel_y, padding=1, groups=c)
        grad_pred = torch.sqrt(grad_pred_x ** 2 + grad_pred_y ** 2 + 1e-6)

        grad_target_x = F.conv2d(target, sobel_x, padding=1, groups=c)
        grad_target_y = F.conv2d(target, sobel_y, padding=1, groups=c)
        grad_target = torch.sqrt(grad_target_x ** 2 + grad_target_y ** 2 + 1e-6)

        return F.l1_loss(grad_pred, grad_target)

    def forward(self, pred_logits, target):
        bce = self.bce_loss(pred_logits, target)
        pred_sigmoid = torch.sigmoid(pred_logits)
        texture = self.gradient_loss(pred_sigmoid, target)
        total_loss = bce + self.alpha * texture
        return total_loss, bce, texture


class GlobalAttentionModule(nn.Module):
    def __init__(self, in_channels: int):
        super(GlobalAttentionModule, self).__init__()
        mid_channels = in_channels // 8
        self.shared_fc1 = nn.Linear(in_channels, mid_channels)
        self.shared_fc2 = nn.Linear(mid_channels, in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, C, _, _ = x.shape
        avg_pool = F.adaptive_avg_pool2d(x, output_size=1).view(batch_size, C)
        max_pool = F.adaptive_max_pool2d(x, output_size=1).view(batch_size, C)

        def _fc_forward(pooled: torch.Tensor) -> torch.Tensor:
            out = F.relu(self.shared_fc1(pooled))
            out = torch.sigmoid(self.shared_fc2(out))
            return out.view(batch_size, C, 1, 1)

        avg_att = _fc_forward(avg_pool)
        max_att = _fc_forward(max_pool)
        att_weight = avg_att + max_att
        return x * att_weight


class ASPPModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 256):
        super(ASPPModule, self).__init__()
        self.out_channels = out_channels
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        )
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv3x3_d6 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=6, dilation=6, bias=False)
        self.conv3x3_d12 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=12, dilation=12, bias=False)
        self.conv3x3_d18 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=18, dilation=18, bias=False)
        self.final_conv = nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, H, W = x.shape
        global_pool = self.global_avg_pool(x)
        global_pool = F.interpolate(global_pool, size=(H, W), mode='bilinear', align_corners=True)
        conv1x1 = self.conv1x1(x)
        conv3x3_d6 = self.conv3x3_d6(x)
        conv3x3_d12 = self.conv3x3_d12(x)
        conv3x3_d18 = self.conv3x3_d18(x)
        concat = torch.cat([global_pool, conv1x1, conv3x3_d6, conv3x3_d12, conv3x3_d18], dim=1)
        out = self.final_conv(concat)
        return out


class DenseSkipConnectionBlock(nn.Module):

    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        total_in_channels = sum(in_channels_list)

        self.conv_block = nn.Sequential(
            nn.Conv2d(total_in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, *inputs):
        target_size = inputs[0].shape[2:]
        aligned_inputs = []

        for inp in inputs:
            if inp.shape[2:] != target_size:
                inp_aligned = F.interpolate(inp, size=target_size,
                                            mode='bilinear', align_corners=True)
                aligned_inputs.append(inp_aligned)
            else:
                aligned_inputs.append(inp)

        concatenated = torch.cat(aligned_inputs, dim=1)
        return self.conv_block(concatenated)


class ResUNetWithUNetPlusPlus_SegRefiner(nn.Module):

    def __init__(self, input_size=(4, 256, 256), num_classes=2, dropout=0.1):
        super().__init__()
        self.in_channels = input_size[0]
        self.num_classes = num_classes
        self.dropout = dropout

        self.encoder1 = self._make_encoder(self.in_channels, 64, use_downsample=True)  # 64, 128x128
        self.encoder2 = self._make_encoder(64, 128, use_downsample=True)  # 128, 64x64
        self.encoder3 = self._make_encoder(128, 256, use_downsample=True)  # 256, 32x32
        self.encoder4 = self._make_encoder(256, 512, use_downsample=True)  # 512, 16x16

        self.bottleneck = ResidualBlockWithSE(512, 1024)  # 1024, 16x16
        self.bottleneck_dropout = nn.Dropout2d(self.dropout)

        self.dense_block_4_0 = DenseSkipConnectionBlock([1024, 512], 512)

        self.up_3_0 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)  # 512→256, 16x16→32x32
        self.dense_block_3_0 = DenseSkipConnectionBlock([256, 256], 256)

        self.up_3_1 = nn.ConvTranspose2d(512, 256, kernel_size=4, stride=4)  # 512→256, 16x16→64x64→32x32
        self.dense_block_3_1 = DenseSkipConnectionBlock([256, 256, 256], 256)

        self.up_2_0 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)  # 256→128, 32x32→64x64
        self.dense_block_2_0 = DenseSkipConnectionBlock([128, 128], 128)

        self.up_2_1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)  # 256→128, 32x32→64x64
        self.dense_block_2_1 = DenseSkipConnectionBlock([128, 128, 128], 128)

        self.up_2_2 = nn.ConvTranspose2d(512, 128, kernel_size=8, stride=8)  # 512→128, 16x16→128x128→64x64
        self.dense_block_2_2 = DenseSkipConnectionBlock([128, 128, 128, 128], 128)

        self.up_1_0 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)  # 128→64, 64x64→128x128
        self.dense_block_1_0 = DenseSkipConnectionBlock([64, 64], 64)

        self.up_1_1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)  # 128→64, 64x64→128x128
        self.dense_block_1_1 = DenseSkipConnectionBlock([64, 64, 64], 64)

        self.up_1_2 = nn.ConvTranspose2d(256, 64, kernel_size=4, stride=4)  # 256→64, 32x32→128x128
        self.dense_block_1_2 = DenseSkipConnectionBlock([64, 64, 64, 64], 64)

        self.up_1_3 = nn.ConvTranspose2d(512, 64, kernel_size=16, stride=16)  # 512→64, 16x16→256x256→128x128
        self.dense_block_1_3 = DenseSkipConnectionBlock([64, 64, 64, 64, 64], 64)

        self.final_conv = nn.Conv2d(64, self.num_classes, kernel_size=1, padding=0)

    def _make_encoder(self, in_channels, out_channels, use_downsample):
        stride = 2 if use_downsample else 1
        return nn.Sequential(
            ResidualBlockWithSE(in_channels, out_channels, stride),
            ResidualBlockWithSE(out_channels, out_channels, stride=1),
            nn.Dropout2d(self.dropout)
        )

    def forward(self, x):
        enc1 = self.encoder1(x)  # (B,64,128,128)
        enc2 = self.encoder2(enc1)  # (B,128,64,64)
        enc3 = self.encoder3(enc2)  # (B,256,32,32)
        enc4 = self.encoder4(enc3)  # (B,512,16,16)

        bottleneck = self.bottleneck(enc4)  # (B,1024,16,16)
        bottleneck = self.bottleneck_dropout(bottleneck)

        X_4_0 = self.dense_block_4_0(bottleneck, enc4)  # (B,512,16,16)

        X_3_0 = self.up_3_0(X_4_0)  # (B,256,32,32)
        X_3_0 = self.dense_block_3_0(X_3_0, enc3)  # (B,256,32,32)

        X_3_1 = self.up_3_1(X_4_0)
        X_3_1 = self.dense_block_3_1(X_3_1, X_3_0, enc3)  # (B,256,32,32)

        X_2_0 = self.up_2_0(X_3_0)  # (B,128,64,64)
        X_2_0 = self.dense_block_2_0(X_2_0, enc2)  # (B,128,64,64)

        X_2_1 = self.up_2_1(X_3_1)
        X_2_1 = self.dense_block_2_1(X_2_1, X_2_0, enc2)  # (B,128,64,64)

        X_2_2 = self.up_2_2(X_4_0)
        X_2_2 = self.dense_block_2_2(X_2_2, X_2_1, X_2_0, enc2)  # (B,128,64,64)

        X_1_0 = self.up_1_0(X_2_0)  # (B,64,128,128)
        X_1_0 = self.dense_block_1_0(X_1_0, enc1)  # (B,64,128,128)

        X_1_1 = self.up_1_1(X_2_1)
        X_1_1 = self.dense_block_1_1(X_1_1, X_1_0, enc1)  # (B,64,128,128)

        X_1_2 = self.up_1_2(X_3_1)
        X_1_2 = self.dense_block_1_2(X_1_2, X_1_1, X_1_0, enc1)  # (B,64,128,128)

        X_1_3 = self.up_1_3(X_4_0)
        X_1_3 = self.dense_block_1_3(X_1_3, X_1_2, X_1_1, X_1_0, enc1)  # (B,64,128,128)

        final_features = X_1_3

        if final_features.shape[2:] != x.shape[2:]:
            final_features = F.interpolate(final_features, size=x.shape[2:],
                                           mode='bilinear', align_corners=True)

        out = self.final_conv(final_features)  # (B,2,256,256)
        return out


class StableDenseResUNet(nn.Module):

    def __init__(self, input_size=(4, 256, 256), num_classes=2, dropout=0.1):
        super().__init__()
        self.in_channels = input_size[0]
        self.num_classes = num_classes
        self.dropout = dropout

        self.encoder1 = self._make_encoder(self.in_channels, 64, True)  # 64, 128x128
        self.encoder2 = self._make_encoder(64, 128, True)  # 128, 64x64
        self.encoder3 = self._make_encoder(128, 256, True)  # 256, 32x32
        self.encoder4 = self._make_encoder(256, 512, True)  # 512, 16x16

        self.bottleneck = ResidualBlockWithSE(512, 1024)  # 1024, 16x16

        self.up_bottleneck_to_3 = nn.ConvTranspose2d(1024, 256, kernel_size=4, stride=4)  # 16→32
        self.up_bottleneck_to_2 = nn.ConvTranspose2d(1024, 128, kernel_size=8, stride=8)  # 16→64
        self.up_bottleneck_to_1 = nn.ConvTranspose2d(1024, 64, kernel_size=16, stride=16)  # 16→128

        self.up4_to_3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)  # 16→32
        self.dense_block_3 = DenseSkipConnectionBlock([256, 256, 256], 256)
        self.up3_to_2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)  # 32→64
        self.dense_block_2 = DenseSkipConnectionBlock([128, 128, 128, 128], 128)
        self.up2_to_1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)  # 64→128
        self.dense_block_1 = DenseSkipConnectionBlock([64, 64, 64, 64, 64], 64)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def _make_encoder(self, in_channels, out_channels, use_downsample):
        stride = 2 if use_downsample else 1
        return nn.Sequential(
            ResidualBlockWithSE(in_channels, out_channels, stride),
            ResidualBlockWithSE(out_channels, out_channels, 1),
            nn.Dropout2d(self.dropout)
        )

    def forward(self, x):
        enc1 = self.encoder1(x)  # (B,64,128,128)
        enc2 = self.encoder2(enc1)  # (B,128,64,64)
        enc3 = self.encoder3(enc2)  # (B,256,32,32)
        enc4 = self.encoder4(enc3)  # (B,512,16,16)

        bottleneck = self.bottleneck(enc4)  # (B,1024,16,16)

        bottleneck_3 = self.up_bottleneck_to_3(bottleneck)  # (B,256,32,32)
        bottleneck_2 = self.up_bottleneck_to_2(bottleneck)  # (B,128,64,64)
        bottleneck_1 = self.up_bottleneck_to_1(bottleneck)  # (B,64,128,128)

        dec3_standard = self.up4_to_3(enc4)  # (B,256,32,32)
        dec3 = self.dense_block_3(dec3_standard, enc3, bottleneck_3)  # (B,256,32,32)

        dec2_standard = self.up3_to_2(dec3)  # (B,128,64,64)
        dec2 = self.dense_block_2(dec2_standard, enc2, bottleneck_2, bottleneck_2)  # (B,128,64,64)

        dec1_standard = self.up2_to_1(dec2)  # (B,64,128,128)
        dec1 = self.dense_block_1(dec1_standard, enc1, bottleneck_1, bottleneck_1, bottleneck_1)  # (B,64,128,128)

        if dec1.shape[2:] != x.shape[2:]:
            dec1 = F.interpolate(dec1, size=x.shape[2:], mode='bilinear', align_corners=True)

        out = self.final_conv(dec1)  # (B,2,256,256)
        return out