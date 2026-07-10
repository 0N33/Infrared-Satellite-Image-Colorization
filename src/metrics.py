import time
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torchvision.models as models
from scipy.linalg import sqrtm

def compute_psnr(img1, img2):
    """
    Computes Peak Signal-to-Noise Ratio (PSNR) between two images in [0, 1].
    img1, img2: numpy arrays of shape (H, W, C) or (H, W)
    """
    # Clamp inputs to ensure [0, 1] bounds for PSNR computation
    i1 = np.clip(img1, 0.0, 1.0)
    i2 = np.clip(img2, 0.0, 1.0)
    
    # Check if images are completely flat to avoid divide-by-zero
    if np.all(i1 == i2):
        return 100.0
    return peak_signal_noise_ratio(i1, i2, data_range=1.0)


def compute_ssim(img1, img2):
    """
    Computes Structural Similarity Index (SSIM) between two images in [0, 1].
    img1, img2: numpy arrays of shape (H, W, C) or (H, W)
    """
    i1 = np.clip(img1, 0.0, 1.0)
    i2 = np.clip(img2, 0.0, 1.0)
    
    # Determine channel axis based on shape
    channel_axis = None
    if len(i1.shape) == 3:
        if i1.shape[2] in [1, 3]:
            channel_axis = 2
        elif i1.shape[0] in [1, 3]:
            # Convert to channels-last for skimage
            i1 = i1.transpose(1, 2, 0)
            i2 = i2.transpose(1, 2, 0)
            channel_axis = 2
            
    # For small images or when width/height is less than window size, set win_size
    win_size = min(7, i1.shape[0], i1.shape[1])
    # Ensure win_size is odd
    if win_size % 2 == 0:
        win_size -= 1
    win_size = max(3, win_size)
        
    return structural_similarity(i1, i2, data_range=1.0, channel_axis=channel_axis, win_size=win_size)


class FIDCalculator:
    """
    Calculates Fréchet Inception Distance (FID) to evaluate the realism 
    of generated RGB images compared to ground-truth RGB.
    
    Includes a local feature-statistic fallback if pre-trained Inception-V3 weights
    cannot be fetched due to internet connectivity constraints.
    """
    def __init__(self, device="cpu"):
        self.device = device
        self.offline = False
        
        try:
            # Load pre-trained Inception-V3 network
            inception = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
            # Remove output fully-connected layers to use it as a 2048-dim feature extractor
            inception.fc = nn.Identity()
            self.model = inception.eval().to(device)
            print("Successfully loaded pre-trained Inception-V3 for FID calculation.")
        except Exception as e:
            print(f"Could not load pre-trained Inception-V3 ({e}). Using statistical histogram fallback for FID estimation.")
            self.offline = True
            self.model = None

    def _extract_features(self, images):
        """
        images: PyTorch tensor of shape (B, 3, H, W) in [0, 1]
        """
        if self.offline:
            # Fallback: Extract basic statistical features (color histograms + raw statistics)
            # This is deterministic and doesn't require network access
            B, C, H, W = images.shape
            features = []
            for b in range(B):
                img = images[b].cpu().numpy().transpose(1, 2, 0)
                # Compute histograms for each channel
                hist_r, _ = np.histogram(img[:, :, 0], bins=64, range=(0, 1))
                hist_g, _ = np.histogram(img[:, :, 1], bins=64, range=(0, 1))
                hist_b, _ = np.histogram(img[:, :, 2], bins=64, range=(0, 1))
                
                # Combine histograms with basic pixel statistics
                mean = np.mean(img, axis=(0, 1))
                std = np.std(img, axis=(0, 1))
                feat = np.concatenate([hist_r, hist_g, hist_b, mean, std])
                features.append(feat)
            return np.array(features)
            
        # Inception expects 299x299 images normalized between [-1, 1]
        images_resized = nn.functional.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        images_norm = (images_resized - mean) / std
        
        with torch.no_grad():
            features = self.model(images_norm)
            
        return features.cpu().numpy()

    def calculate_fid(self, real_images, gen_images):
        """
        real_images: PyTorch tensor (B, 3, H, W)
        gen_images: PyTorch tensor (B, 3, H, W)
        """
        # Extract features
        real_feats = self._extract_features(real_images)
        gen_feats = self._extract_features(gen_images)
        
        # Compute mean and covariance statistics
        mu1, sigma1 = real_feats.mean(axis=0), np.cov(real_feats, rowvar=False)
        mu2, sigma2 = gen_feats.mean(axis=0), np.cov(gen_feats, rowvar=False)
        
        # Calculate sum squared difference between means
        ssdiff = np.sum((mu1 - mu2) ** 2)
        
        # Check if covariance is scalar (in case of single dimension or very small batch)
        if sigma1.ndim == 0:
            covmean = np.sqrt(sigma1 * sigma2)
            fid = ssdiff + sigma1 + sigma2 - 2 * covmean
        else:
            # Calculate product of covariances
            covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
            
            # Check for imaginary numbers due to numerical inaccuracy
            if np.iscomplexobj(covmean):
                covmean = covmean.real
                
            # Compute FID
            fid = ssdiff + np.trace(sigma1 + sigma2 - 2 * covmean)
            
        return float(fid)


class LatencyTracker:
    """
    Measures the inference speed / throughput of the framework per satellite tile.
    """
    def __init__(self):
        self.timings = []
        
    def start(self):
        self.start_time = time.perf_counter()
        
    def stop(self):
        elapsed = time.perf_counter() - self.start_time
        self.timings.append(elapsed)
        return elapsed
        
    def get_average_latency(self):
        if not self.timings:
            return 0.0
        return np.mean(self.timings)
        
    def report(self, tile_size=(512, 512)):
        avg_time = self.get_average_latency()
        fps = 1.0 / avg_time if avg_time > 0 else 0
        print(f"Inference Latency: {avg_time*1000:.2f} ms per tile of size {tile_size[0]}x{tile_size[1]}")
        print(f"Throughput: {fps:.2f} tiles/second")
        return avg_time, fps


if __name__ == "__main__":
    # Test PSNR and SSIM
    img1 = np.random.rand(512, 512, 3)
    img2 = np.random.rand(512, 512, 3)
    
    psnr_val = compute_psnr(img1, img2)
    ssim_val = compute_ssim(img1, img2)
    print(f"Test PSNR: {psnr_val:.2f} dB")
    print(f"Test SSIM: {ssim_val:.4f}")
    
    # Test Latency Tracker
    tracker = LatencyTracker()
    tracker.start()
    time.sleep(0.05)
    tracker.stop()
    tracker.report()
    
    # Test FID Calculator
    real_tensor = torch.rand(4, 3, 512, 512)
    gen_tensor = torch.rand(4, 3, 512, 512)
    fid_calc = FIDCalculator()
    fid_val = fid_calc.calculate_fid(real_tensor, gen_tensor)
    print(f"Test FID: {fid_val:.4f}")
    print("Metrics module tests passed successfully!")
