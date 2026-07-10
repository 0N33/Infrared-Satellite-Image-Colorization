import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

def rgb_to_lab(rgb):
    # sRGB gamma expansion
    rgb_linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    
    # XYZ transformation matrix for D65
    r, g, b = rgb_linear[:, 0], rgb_linear[:, 1], rgb_linear[:, 2]
    x = r * 0.412453 + g * 0.357580 + b * 0.180423
    y = r * 0.212671 + g * 0.715160 + b * 0.072169
    z = r * 0.019334 + g * 0.119193 + b * 0.950227
    
    # Normalize for D65 white point
    x = x / 0.950456
    y = y / 1.00000
    z = z / 1.088754
    
    # f(t)
    epsilon = 0.008856
    kappa = 903.3
    
    def f(t):
        return torch.where(t > epsilon, torch.pow(t + 1e-6, 1.0/3.0), (kappa * t + 16.0) / 116.0)
        
    fx = f(x)
    fy = f(y)
    fz = f(z)
    
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    
    return torch.stack([L, a, b_chan], dim=1)

def lab_to_rgb(lab):
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    
    epsilon = 0.008856
    kappa = 903.3
    
    def f_inv(t):
        t3 = torch.pow(t, 3.0)
        return torch.where(t3 > epsilon, t3, (116.0 * t - 16.0) / kappa)
        
    x = f_inv(fx) * 0.950456
    y = f_inv(fy) * 1.00000
    z = f_inv(fz) * 1.088754
    
    # XYZ to RGB
    r = x * 3.2404542 - y * 1.5371385 - z * 0.4985314
    g = -x * 0.9692660 + y * 1.8760108 + z * 0.0415560
    b_rgb = x * 0.0556434 - y * 0.2040259 + z * 1.0572252
    
    rgb_linear = torch.stack([r, g, b_rgb], dim=1)
    rgb_linear = torch.clamp(rgb_linear, 0.0, 1.0)
    
    # Gamma compression
    rgb = torch.where(rgb_linear > 0.0031308, 1.055 * torch.pow(rgb_linear + 1e-6, 1.0/2.4) - 0.055, 12.92 * rgb_linear)
    return torch.clamp(rgb, 0.0, 1.0)


class ResizeConv2d(nn.Module):
    """
    Bilinear upsampling followed by standard convolution to replace nn.ConvTranspose2d.
    Eliminates checkerboard artifacts.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=True):
        super(ResizeConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=bias)
        
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        return self.conv(x)


class UNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, down=True, use_bn=True, use_dropout=False):
        super(UNetBlock, self).__init__()
        self.down = down
        
        if down:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=not use_bn)
        else:
            self.conv = ResizeConv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn)
            
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else None
        self.activation = nn.LeakyReLU(0.2, inplace=True) if down else nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5) if use_dropout else None
        
    def forward(self, x):
        out = self.conv(x)
        if self.bn:
            out = self.bn(out)
        if self.dropout:
            out = self.dropout(out)
        return self.activation(out)


class IRToRGBGenerator(nn.Module):
    """
    U-Net Generator translating high-resolution monochrome Infrared (IR)
    images into 3-channel RGB images using CIE Lab color space routing.
    The L channel is derived from the thermal input, ensuring 0% spatial distortion
    of features, while the network learns only the chrominance a* and b* channels.
    """
    def __init__(self, in_channels=1, out_channels=3):
        super(IRToRGBGenerator, self).__init__()
        
        # Encoder (Downsampling)
        self.down1 = UNetBlock(in_channels, 64, down=True, use_bn=False)  # 256x256
        self.down2 = UNetBlock(64, 128, down=True, use_bn=True)           # 128x128
        self.down3 = UNetBlock(128, 256, down=True, use_bn=True)          # 64x64
        self.down4 = UNetBlock(256, 512, down=True, use_bn=True)          # 32x32
        self.down5 = UNetBlock(512, 512, down=True, use_bn=True)          # 16x16
        self.down6 = UNetBlock(512, 512, down=True, use_bn=True)          # 8x8
        self.down7 = UNetBlock(512, 512, down=True, use_bn=True)          # 4x4
        self.bottleneck = UNetBlock(512, 512, down=True, use_bn=False)    # 2x2
        
        # Decoder (Upsampling)
        self.up1 = UNetBlock(512, 512, down=False, use_bn=True, use_dropout=True)       # 4x4
        self.up2 = UNetBlock(1024, 512, down=False, use_bn=True, use_dropout=True)      # 8x8
        self.up3 = UNetBlock(1024, 512, down=False, use_bn=True, use_dropout=True)      # 16x16
        self.up4 = UNetBlock(1024, 512, down=False, use_bn=True)                        # 32x32
        self.up5 = UNetBlock(1024, 256, down=False, use_bn=True)                        # 64x64
        self.up6 = UNetBlock(512, 128, down=False, use_bn=True)                         # 128x128
        self.up7 = UNetBlock(256, 64, down=False, use_bn=True)                          # 256x256
        
        # Final output layer maps to 2 channels (a and b in Lab space)
        self.final_up = ResizeConv2d(128, 2, kernel_size=3, padding=1, bias=True)       # 512x512
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        # Encoder passes and cache activations for skip connections
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        bn = self.bottleneck(d7)
        
        # Decoder passes with skip connections (concatenation)
        u1 = self.up1(bn)
        u2 = self.up2(torch.cat([u1, d7], dim=1))
        u3 = self.up3(torch.cat([u2, d6], dim=1))
        u4 = self.up4(torch.cat([u3, d5], dim=1))
        u5 = self.up5(torch.cat([u4, d4], dim=1))
        u6 = self.up6(torch.cat([u5, d3], dim=1))
        u7 = self.up7(torch.cat([u6, d2], dim=1))
        
        # Predict chrominance (a*, b*)
        ab = self.tanh(self.final_up(torch.cat([u7, d1], dim=1)))
        
        # Scale ab from [-1, 1] to [-128, 127]
        ab_scaled = ab * 128.0
        
        # Derive L channel from thermal input (range [0, 100])
        L = x * 100.0
        
        # Reconstruct Lab and convert to sRGB
        lab = torch.cat([L, ab_scaled], dim=1)
        rgb = lab_to_rgb(lab)
        return rgb


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator with Spectral Normalization for conditional GAN training.
    """
    def __init__(self, in_channels=4):
        super(Discriminator, self).__init__()
        
        def block(in_c, out_c, stride=2, normalize=True):
            layers = [nn.utils.spectral_norm(nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1, bias=not normalize))]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
            
        self.model = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_channels, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            block(64, 128, stride=2),
            block(128, 256, stride=2),
            block(256, 512, stride=1),
            nn.utils.spectral_norm(nn.Conv2d(512, 1, 4, stride=1, padding=1))
        )
        
    def forward(self, ir, rgb):
        # Concatenate along channel dimension
        x = torch.cat([ir, rgb], dim=1)
        return self.model(x)


class VGGPerceptualLoss(nn.Module):
    """
    Computes Perceptual Loss based on feature differences extracted from a 
    pre-trained VGG-16 network. Focuses on content and texture features 
    rather than absolute pixel values.
    """
    def __init__(self):
        super(VGGPerceptualLoss, self).__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        self.features = nn.Sequential(*list(vgg.features.children())[:16]).eval()
        for param in self.features.parameters():
            param.requires_grad = False
            
        self.l1_loss = nn.L1Loss()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
    def _normalize(self, x):
        return (x - self.mean) / self.std
        
    def forward(self, generated, target):
        gen_norm = self._normalize(generated)
        targ_norm = self._normalize(target)
        
        gen_feats = self.features(gen_norm)
        targ_feats = self.features(targ_norm)
        
        return self.l1_loss(gen_feats, targ_feats)


if __name__ == "__main__":
    # Test U-Net shape correctness
    gen = IRToRGBGenerator()
    dummy_ir = torch.randn(2, 1, 512, 512)
    dummy_rgb = gen(dummy_ir)
    print("Input shape:", dummy_ir.shape)
    print("Output RGB shape:", dummy_rgb.shape)
    assert dummy_rgb.shape == (2, 3, 512, 512), "Colorization Generator output shape mismatch!"
    
    # Test Discriminator shape correctness
    disc = Discriminator()
    dummy_disc_out = disc(dummy_ir, dummy_rgb)
    print("Discriminator output shape:", dummy_disc_out.shape)
    assert dummy_disc_out.ndim == 4
    
    # Test Perceptual Loss instantiation
    try:
        loss_fn = VGGPerceptualLoss()
        loss_val = loss_fn(dummy_rgb, torch.rand(2, 3, 512, 512))
        print("Perceptual loss test value:", loss_val.item())
        print("Colorization model and loss tests passed successfully!")
    except Exception as e:
        print("VGGPerceptualLoss initialization failed or weights download unavailable:", e)
