"""U-Net for the three trimap classes (Milestone 2, semantic segmentation).

Encoder: torchvision ResNet-34 with ImageNet weights, classification head removed, all layers fine-tuned.
Decoder: written here and trained from scratch. Each step doubles the resolution, concatenates the encoder
feature map of the same size (the skip connection) and applies two 3x3 convolutions.

    input  3 x 256 x 256
    stem      64 x 128 x 128  --------------- skip -------------> d2   64 x 128 x 128 -> d1 32 x 256 x 256
    layer1    64 x  64 x  64  ---------- skip ----------> d3   64 x 64 x 64
    layer2   128 x  32 x  32  ----- skip -----> d4  128 x 32 x 32
    layer3   256 x  16 x  16  - skip -> d5  256 x 16 x 16
    layer4   512 x   8 x   8  (bottleneck)
    head: 1x1 convolution, 32 -> 3 logits per pixel
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

N_SEG_CLASSES = 3


class DecoderBlock(nn.Module):
    """Upsample x2, concatenate the skip connection (if there is one), two conv-BN-ReLU layers."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetResNet34(nn.Module):
    """Input (B, 3, H, W) normalised with the ImageNet statistics; H and W multiples of 32.
    Output (B, 3, H, W) logits in the order pet, background, border."""

    def __init__(self, n_classes=N_SEG_CLASSES, pretrained=True):
        super().__init__()
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.d5 = DecoderBlock(512, 256, 256)
        self.d4 = DecoderBlock(256, 128, 128)
        self.d3 = DecoderBlock(128, 64, 64)
        self.d2 = DecoderBlock(64, 64, 64)
        self.d1 = DecoderBlock(64, 0, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.layer1(self.pool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        x = self.layer4(s4)
        x = self.d5(x, s4)
        x = self.d4(x, s3)
        x = self.d3(x, s2)
        x = self.d2(x, s1)
        x = self.d1(x)
        return self.head(x)

    def encoder_modules(self):
        return [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]


def model_summary(model):
    """Parameter counts and float32 size, for the report and Table 2.2."""
    enc = sum(p.numel() for m in model.encoder_modules() for p in m.parameters())
    total = sum(p.numel() for p in model.parameters())
    size = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
    return {
        "parameters": int(total),
        "parameters_pretrained_encoder": int(enc),
        "parameters_new_decoder_and_head": int(total - enc),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "size_mb": size / 2 ** 20,
    }
