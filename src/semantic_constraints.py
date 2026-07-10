import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticSegmenter(nn.Module):
    """
    Lightweight U-Net segmentation network that predicts land cover classes 
    from the single-channel high-resolution IR image.
    
    Classes:
    - 0: Water
    - 1: Vegetation
    - 2: Urban
    - 3: Barren
    """
    def __init__(self, in_channels=1, num_classes=4):
        super(SemanticSegmenter, self).__init__()
        
        # Simple U-Net structure
        # Down
        self.d1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(2, 2)
        
        self.d2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Up
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.u2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.u1 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.final = nn.Conv2d(32, num_classes, kernel_size=1)
        
    def forward(self, x):
        # Down 1
        x1 = self.d1(x)
        # Down 2
        x2 = self.pool(x1)
        x2 = self.d2(x2)
        # Bottleneck
        bn = self.pool(x2)
        bn = self.bottleneck(bn)
        # Up 2 (with skip)
        up_x2 = self.up2(bn)
        up_x2 = torch.cat([up_x2, x2], dim=1)
        x_up2 = self.u2(up_x2)
        # Up 1 (with skip)
        up_x1 = self.up1(x_up2)
        up_x1 = torch.cat([up_x1, x1], dim=1)
        x_up1 = self.u1(up_x1)
        
        # Final logits
        logits = self.final(x_up1)
        return logits


class SemanticConstraintLoss(nn.Module):
    """
    Differentiable semantic loss that penalizes colorization outputs 
    if they mismatch expected class RGB centroids.
    """
    def __init__(self, num_classes=4):
        super(SemanticConstraintLoss, self).__init__()
        self.num_classes = num_classes
        
        centroids = torch.tensor([
            [0.05, 0.20, 0.47],  # Water (Class 0)
            [0.13, 0.55, 0.13],  # Vegetation (Class 1)
            [0.45, 0.45, 0.45],  # Urban (Class 2)
            [0.82, 0.70, 0.55]   # Barren (Class 3)
        ], dtype=torch.float32)
        
        self.register_buffer("centroids", centroids)
        
    def forward(self, generated_rgb, segment_probs):
        """
        generated_rgb: (B, 3, H, W) in [0, 1] range
        segment_probs: (B, num_classes, H, W) - Softmax probabilities
        """
        loss = 0.0
        for c in range(self.num_classes):
            centroid = self.centroids[c].view(1, 3, 1, 1)
            dist_sq = torch.sum((generated_rgb - centroid) ** 2, dim=1)
            prob_map = segment_probs[:, c, :, :]
            loss += torch.mean(prob_map * dist_sq)
            
        return loss


class PhysicsInformedLoss(nn.Module):
    """
    Differentiable Physics-Informed Radiative Constraint Loss with Huber penalty
    to prevent gradient explosions at high-frequency boundaries.
    """
    def __init__(self, beta=0.1):
        super(PhysicsInformedLoss, self).__init__()
        self.beta = beta
        
    def forward(self, generated_rgb, hr_ir, segment_probs):
        """
        generated_rgb: (B, 3, H, W) - predicted RGB image
        hr_ir: (B, 1, H, W) - normalized physical temperature (Band 10)
        segment_probs: (B, 4, H, W) - predicted class probabilities
        """
        R, G, B = generated_rgb[:, 0], generated_rgb[:, 1], generated_rgb[:, 2]
        albedo = 0.299 * R + 0.587 * G + 0.114 * B
        T = hr_ir.squeeze(1) # (B, H, W)
        
        p_water = segment_probs[:, 0]
        p_veg = segment_probs[:, 1]
        p_urban = segment_probs[:, 2]
        p_barren = segment_probs[:, 3]
        
        def huber(a, b):
            if isinstance(b, float):
                target = torch.full_like(a, b)
            else:
                target = b
            return F.smooth_l1_loss(a, target, beta=self.beta, reduction='none')
            
        # 1. Water Physics: Low albedo and low temperature (target T -> 0.15, albedo -> 0.15)
        loss_water = p_water * (huber(T, 0.15) + huber(albedo, 0.15))
        
        # 2. Veg Transpiration: Cool temperature (T <= 0.45) and green > red
        loss_veg_temp = huber(torch.clamp(T - 0.45, min=0.0), 0.0)
        loss_veg_color = huber(torch.clamp(R - G, min=0.0), 0.0)
        loss_veg = p_veg * (loss_veg_temp + loss_veg_color)
        
        # 3. Urban Heat Island: High temperature (T -> 0.88)
        loss_urban = p_urban * huber(T, 0.88)
        
        # 4. Barren Soil: Medium-high temperature (T -> 0.62)
        loss_barren = p_barren * huber(T, 0.62)
        
        return torch.mean(loss_water + loss_veg + loss_urban + loss_barren)


class PostProcessingGuard:
    """
    Enforces semantic constraints on the generated RGB images
    during inference using soft, differentiable sigmoid blending.
    """
    def __init__(self, water_thresh=0.7, veg_thresh=0.7):
        self.water_thresh = water_thresh
        self.veg_thresh = veg_thresh
        
        # RGB Targets
        self.water_color = torch.tensor([0.05, 0.20, 0.47]).view(1, 3, 1, 1)
        self.veg_color = torch.tensor([0.13, 0.55, 0.13]).view(1, 3, 1, 1)
        
    def apply_guard(self, gen_rgb, seg_probs, water_blend=0.6, veg_blend=0.5):
        is_numpy = not isinstance(gen_rgb, torch.Tensor)
        
        if is_numpy:
            gen_rgb_t = torch.from_numpy(gen_rgb.transpose(2, 0, 1)).unsqueeze(0).float()
            seg_probs_t = torch.from_numpy(seg_probs.transpose(2, 0, 1)).unsqueeze(0).float()
        else:
            gen_rgb_t = gen_rgb.clone()
            seg_probs_t = seg_probs.clone()
            
        device = gen_rgb_t.device
        water_color = self.water_color.to(device)
        veg_color = self.veg_color.to(device)
        
        # Correct Water via soft sigmoid thresholding (steepness = 100.0)
        water_prob = seg_probs_t[:, 0:1, :, :]
        soft_water_mask = torch.sigmoid((water_prob - self.water_thresh) * 100.0)
        gen_rgb_t = (1.0 - soft_water_mask * water_blend) * gen_rgb_t + (soft_water_mask * water_blend) * water_color
        
        # Correct Vegetation via soft sigmoid thresholding (steepness = 100.0)
        veg_prob = seg_probs_t[:, 1:2, :, :]
        soft_veg_mask = torch.sigmoid((veg_prob - self.veg_thresh) * 100.0)
        gen_rgb_t = (1.0 - soft_veg_mask * veg_blend) * gen_rgb_t + (soft_veg_mask * veg_blend) * veg_color
        
        gen_rgb_t = torch.clamp(gen_rgb_t, 0.0, 1.0)
        
        if is_numpy:
            return gen_rgb_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        return gen_rgb_t


if __name__ == "__main__":
    # Test shape correctness
    segmenter = SemanticSegmenter(in_channels=1, num_classes=4)
    dummy_ir = torch.randn(2, 1, 512, 512)
    logits = segmenter(dummy_ir)
    print("Segmenter input shape:", dummy_ir.shape)
    print("Segmenter logits shape:", logits.shape)
    assert logits.shape == (2, 4, 512, 512)
    
    # Test Physics-Informed Loss
    physics_fn = PhysicsInformedLoss()
    dummy_rgb = torch.rand(2, 3, 512, 512)
    probs = F.softmax(logits, dim=1)
    loss_val = physics_fn(dummy_rgb, dummy_ir, probs)
    print("Physics loss value:", loss_val.item())
    
    # Test Guard
    guard = PostProcessingGuard()
    guarded_rgb = guard.apply_guard(dummy_rgb, probs)
    print("Guarded shape:", guarded_rgb.shape)
    assert guarded_rgb.shape == (2, 3, 512, 512)
    print("Semantic constraints module tests passed successfully!")
