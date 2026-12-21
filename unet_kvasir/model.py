import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)

class Encoder(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.enc = nn.Sequential(nn.MaxPool2d(2), ConvBlock(in_c, out_c))
    def forward(self, x): return self.enc(x)

class Decoder(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1)
        self.conv = ConvBlock(in_c, out_c)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        return self.conv(torch.cat([x2, x1], dim=1))

class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=2):
        super().__init__()
        self.in_conv = ConvBlock(n_channels, 64)
        self.enc1, self.enc2 = Encoder(64, 128), Encoder(128, 256)
        self.enc3, self.enc4 = Encoder(256, 512), Encoder(512, 1024)
        self.dec1, self.dec2 = Decoder(1024, 512), Decoder(512, 256)
        self.dec3, self.dec4 = Decoder(256, 128), Decoder(128, 64)
        self.out_conv = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        x1 = self.in_conv(x)
        x2 = self.enc1(x1); x3 = self.enc2(x2)
        x4 = self.enc3(x3); x5 = self.enc4(x4)
        x = self.dec1(x5, x4); x = self.dec2(x, x3)
        x = self.dec3(x, x2);  x = self.dec4(x, x1)
        return self.out_conv(x)