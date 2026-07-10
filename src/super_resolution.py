import torch
import torch.nn as nn

class IRSuperResolutionNet(nn.Module):
    """
    Efficient Sub-Pixel Convolutional Neural Network (ESPCN) for upscaling
    monochrome Infrared (IR) images by a factor of 2 (from 200m to 100m).
    
    This architecture performs convolutions in the low-resolution space and 
    uses a PixelShuffle layer at the end, minimizing computation and memory usage.
    """
    def __init__(self, upscale_factor=2):
        super(IRSuperResolutionNet, self).__init__()
        self.upscale_factor = upscale_factor
        
        # Feature extraction in LR space
        self.conv1 = nn.Conv2d(1, 64, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU(inplace=True)
        
        # Sub-pixel mapping layer
        # Output channels = input_channels * (upscale_factor^2) = 1 * 4 = 4
        self.conv4 = nn.Conv2d(32, 1 * (upscale_factor ** 2), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        
        # Final sharpening adjustment
        self.final_conv = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Input shape: (B, 1, H_lr, W_lr)
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        out = self.relu3(self.conv3(out))
        
        # Rearrange pixels to upscale by 2x
        out = self.pixel_shuffle(self.conv4(out)) # (B, 1, H_lr * 2, W_lr * 2)
        
        # Sharpening and clamping to [0, 1] range
        out = self.sigmoid(self.final_conv(out))
        return out


if __name__ == "__main__":
    # Test shape correctness for 2x upscale (e.g. 200m -> 100m)
    model = IRSuperResolutionNet(upscale_factor=2)
    dummy_in = torch.randn(4, 1, 256, 256) # Batch size of 4, LR 256x256
    dummy_out = model(dummy_in)
    print("Input shape:", dummy_in.shape)
    print("Output shape:", dummy_out.shape) # Should be (4, 1, 512, 512)
    assert dummy_out.shape == (4, 1, 512, 512), "Super-Resolution output shape mismatch for 2x upscale!"
    print("Super-Resolution model shape test passed successfully!")
