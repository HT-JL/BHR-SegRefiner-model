# models/refinement_unet.py
import torch
import torch.nn as nn


class RefinementUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=2, base_channels=32):
        super().__init__()

        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4)
        self.enc4 = self._block(base_channels * 4, base_channels * 8)

        self.bottleneck = self._block(base_channels * 8, base_channels * 16)

        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, kernel_size=2, stride=2)
        self.dec4 = self._block(base_channels * 16, base_channels * 8)

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = self._block(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = self._block(base_channels * 2, base_channels)

        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        self.pool = nn.MaxPool2d(2)

    def _block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        bottleneck = self.bottleneck(self.pool(e4))

        d4 = self.up4(bottleneck)
        d4 = d4[:, :, :e4.size(2), :e4.size(3)]
        d4 = torch.cat([d4, e4], dim=1)
        del e4
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = d3[:, :, :e3.size(2), :e3.size(3)]
        d3 = torch.cat([d3, e3], dim=1)
        del e3
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = d2[:, :, :e2.size(2), :e2.size(3)]
        d2 = torch.cat([d2, e2], dim=1)
        del e2
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = d1[:, :, :e1.size(2), :e1.size(3)]
        d1 = torch.cat([d1, e1], dim=1)
        del e1
        d1 = self.dec1(d1)

        output = self.final_conv(d1)
        del d1, d2, d3, d4, bottleneck
        return output