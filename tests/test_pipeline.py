import unittest
import torch
import numpy as np

from src.data_loader import SyntheticSatelliteDataset
from src.super_resolution import IRSuperResolutionNet
from src.colorization import IRToRGBGenerator
from src.semantic_constraints import SemanticSegmenter, SemanticConstraintLoss, PhysicsInformedLoss, PostProcessingGuard
from src.metrics import compute_psnr, compute_ssim

class TestIRColorizationPipeline(unittest.TestCase):
    
    def test_dataset_shapes(self):
        """Verify that SyntheticSatelliteDataset yields tensors with correct shapes and types."""
        dataset = SyntheticSatelliteDataset(num_samples=2, image_size=256, lr_size=128)
        lr_ir, hr_ir, rgb, mask = dataset[0]
        
        # Check shapes (note that dataset generates according to input sizes, matching 2x scale)
        self.assertEqual(lr_ir.shape, (1, 128, 128))
        self.assertEqual(hr_ir.shape, (1, 256, 256))
        self.assertEqual(rgb.shape, (3, 256, 256))
        self.assertEqual(mask.shape, (256, 256))
        
        # Check data types
        self.assertEqual(lr_ir.dtype, torch.float32)
        self.assertEqual(hr_ir.dtype, torch.float32)
        self.assertEqual(rgb.dtype, torch.float32)
        self.assertEqual(mask.dtype, torch.int64)
        
        # Check value bounds
        self.assertTrue(0.0 <= lr_ir.min() and lr_ir.max() <= 1.0)
        self.assertTrue(0.0 <= hr_ir.min() and hr_ir.max() <= 1.0)
        self.assertTrue(0.0 <= rgb.min() and rgb.max() <= 1.0)
        
    def test_sr_model(self):
        """Verify that IRSuperResolutionNet correctly performs 2x spatial upscaling."""
        model = IRSuperResolutionNet(upscale_factor=2)
        x = torch.randn(2, 1, 128, 128) # Batch size of 2, 128x128 LR
        out = model(x)
        self.assertEqual(out.shape, (2, 1, 256, 256))
        self.assertTrue(0.0 <= out.min() and out.max() <= 1.0)
        
    def test_color_model(self):
        """Verify that IRToRGBGenerator translates single-channel IR to 3-channel RGB with matching spatial size."""
        model = IRToRGBGenerator()
        x = torch.randn(1, 1, 256, 256)
        out = model(x)
        self.assertEqual(out.shape, (1, 3, 256, 256))
        self.assertTrue(0.0 <= out.min() and out.max() <= 1.0)
        
    def test_segmenter_model(self):
        """Verify that SemanticSegmenter returns correct logits size for land-cover classification."""
        model = SemanticSegmenter(in_channels=1, num_classes=4)
        x = torch.randn(2, 1, 128, 128)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 4, 128, 128))
        
    def test_losses(self):
        """Verify that SemanticConstraintLoss computes valid differentiable scalar loss values."""
        loss_fn = SemanticConstraintLoss(num_classes=4)
        gen_rgb = torch.rand(2, 3, 64, 64, requires_grad=True)
        seg_probs = torch.softmax(torch.randn(2, 4, 64, 64), dim=1)
        
        loss = loss_fn(gen_rgb, seg_probs)
        self.assertEqual(loss.ndim, 0)
        self.assertGreater(loss.item(), 0.0)
        
        loss.backward()
        self.assertIsNotNone(gen_rgb.grad)
        
    def test_physics_loss(self):
        """Verify that PhysicsInformedLoss computes valid differentiable scalar loss values."""
        loss_fn = PhysicsInformedLoss()
        gen_rgb = torch.rand(2, 3, 64, 64, requires_grad=True)
        hr_ir = torch.rand(2, 1, 64, 64)
        seg_probs = torch.softmax(torch.randn(2, 4, 64, 64), dim=1)
        
        loss = loss_fn(gen_rgb, hr_ir, seg_probs)
        self.assertEqual(loss.ndim, 0)
        self.assertGreater(loss.item(), 0.0)
        
        loss.backward()
        self.assertIsNotNone(gen_rgb.grad)
        
    def test_guard(self):
        """Verify that PostProcessingGuard applies color limits without altering image shapes."""
        guard = PostProcessingGuard(water_thresh=0.5, veg_thresh=0.5)
        gen_rgb = torch.zeros(1, 3, 128, 128)
        seg_probs = torch.zeros(1, 4, 128, 128)
        
        seg_probs[0, 0, :64, :] = 1.0
        seg_probs[0, 1, 64:, :] = 1.0
        
        guarded = guard.apply_guard(gen_rgb, seg_probs)
        self.assertEqual(guarded.shape, gen_rgb.shape)
        
        water_px = guarded[0, :, 10, 10].numpy()
        np.testing.assert_allclose(water_px, [0.03, 0.12, 0.282], atol=1e-5)
        
        veg_px = guarded[0, :, 80, 10].numpy()
        np.testing.assert_allclose(veg_px, [0.065, 0.275, 0.065], atol=1e-5)
        
    def test_image_metrics(self):
        """Verify PSNR and SSIM calculation helper functions."""
        img1 = np.ones((64, 64, 3))
        img2 = np.zeros((64, 64, 3))
        
        psnr = compute_psnr(img1, img2)
        ssim = compute_ssim(img1, img2)
        
        self.assertTrue(psnr >= 0)
        self.assertTrue(0.0 <= ssim <= 1.0)
        
        self.assertEqual(compute_psnr(img1, img1), 100.0)
        self.assertEqual(compute_ssim(img1, img1), 1.0)

if __name__ == "__main__":
    unittest.main()
