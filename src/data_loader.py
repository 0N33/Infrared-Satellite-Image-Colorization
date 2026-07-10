import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt

class SyntheticSatelliteDataset(Dataset):
    """
    Generates synthetic satellite image pairs (IR and RGB) with corresponding 
    land cover segmentation masks.
    
    This is configured to match the ISRO workflow:
    - Input: Low-Resolution single-channel TIR image @ 200m (256x256)
    - Output: High-Resolution single-channel TIR image @ 100m (512x512)
    - Target: Colorized RGB image @ 100m (512x512)
    
    Classes:
    - 0: Water (RGB: Dark Blue, IR: Cold / Low)
    - 1: Vegetation (RGB: Green, IR: Cool / Medium-Low)
    - 2: Urban / Built-up (RGB: Grey/Brown, IR: Hot / High)
    - 3: Barren / Soil (RGB: Tan/Yellow, IR: Warm / Medium-High)
    """
    def __init__(self, num_samples=100, image_size=512, lr_size=256, transform=None):
        self.num_samples = num_samples
        self.image_size = image_size  # Target 100m resolution image size (512x512)
        self.lr_size = lr_size        # Input 200m resolution image size (256x256)
        self.transform = transform
        
    def __len__(self):
        return self.num_samples
        
    def _generate_synthetic_tile(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
            
        # Create blank canvas for RGB (3 channels, 0-255) and semantic mask (1 channel)
        rgb = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        
        # 1. Fill background with Barren Soil (class 3)
        # RGB: [210, 180, 140] (Tan), IR base: 0.65
        rgb[:, :] = [140, 180, 210]  # OpenCV BGR: Tan/Yellow is B=140, G=180, R=210
        mask[:, :] = 3
        
        # 2. Add Vegetation areas (class 1) - random blobs
        # RGB: [34, 139, 34] (Forest Green), IR base: 0.42
        num_forests = np.random.randint(3, 8)
        for _ in range(num_forests):
            cx = np.random.randint(50, self.image_size - 50)
            cy = np.random.randint(50, self.image_size - 50)
            radius = np.random.randint(60, 150)
            # Create a blob by drawing overlapping circles
            for _ in range(5):
                rx = cx + np.random.randint(-30, 30)
                ry = cy + np.random.randint(-30, 30)
                rr = radius + np.random.randint(-20, 20)
                cv2.circle(rgb, (rx, ry), rr, (34, 139, 34)[::-1], -1)  # BGR
                cv2.circle(mask, (rx, ry), rr, 1, -1)
                
        # 3. Add Water bodies (class 0) - lakes or winding rivers
        # RGB: [10, 50, 120] (Dark Blue), IR base: 0.15
        num_lakes = np.random.randint(1, 3)
        for _ in range(num_lakes):
            cx = np.random.randint(100, self.image_size - 100)
            cy = np.random.randint(100, self.image_size - 100)
            radius = np.random.randint(40, 90)
            cv2.circle(rgb, (cx, cy), radius, (10, 50, 120)[::-1], -1)  # BGR
            cv2.circle(mask, (cx, cy), radius, 0, -1)
            
        # Draw a river sometimes
        if np.random.rand() > 0.4:
            points = []
            start_x = 0
            start_y = np.random.randint(50, self.image_size - 50)
            points.append((start_x, start_y))
            for i in range(1, 6):
                x = int(i * (self.image_size / 5))
                y = start_y + np.random.randint(-80, 80)
                y = np.clip(y, 20, self.image_size - 20)
                points.append((x, y))
            for i in range(len(points) - 1):
                cv2.line(rgb, points[i], points[i+1], (10, 50, 120)[::-1], thickness=np.random.randint(15, 30))
                cv2.line(mask, points[i], points[i+1], 0, thickness=np.random.randint(15, 30))
                
        # 4. Add Urban structures (class 2) - roads and buildings
        # RGB: [100, 100, 100] (Grey) or [150, 75, 0] (Brownish roofs), IR base: 0.88
        num_roads = np.random.randint(2, 5)
        for _ in range(num_roads):
            thickness = np.random.randint(6, 12)
            if np.random.rand() > 0.5:
                rx = np.random.randint(50, self.image_size - 50)
                cv2.line(rgb, (rx, 0), (rx, self.image_size), (100, 100, 100), thickness)
                cv2.line(mask, (rx, 0), (rx, self.image_size), 2, thickness)
            else:
                ry = np.random.randint(50, self.image_size - 50)
                cv2.line(rgb, (0, ry), (self.image_size, ry), (100, 100, 100), thickness)
                cv2.line(mask, (0, ry), (self.image_size, ry), 2, thickness)
                
        # Draw building blocks
        num_buildings = np.random.randint(10, 30)
        for _ in range(num_buildings):
            bx = np.random.randint(50, self.image_size - 50)
            by = np.random.randint(50, self.image_size - 50)
            bw = np.random.randint(15, 40)
            bh = np.random.randint(15, 40)
            if mask[by + bh//2, bx + bw//2] != 0:
                color = (np.random.randint(120, 180), np.random.randint(120, 180), np.random.randint(120, 180))
                cv2.rectangle(rgb, (bx, by), (bx + bw, by + bh), color, -1)
                cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 2, -1)
                
        # 5. Generate high-resolution IR band (HR IR @ 100m) based on semantic mask
        # We model the IR values with class-specific means and some spatial noise
        # Class IR mapping: Water (0.15), Veg (0.42), Urban (0.88), Barren (0.62)
        hr_ir = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        hr_ir[mask == 0] = 0.15
        hr_ir[mask == 1] = 0.42
        hr_ir[mask == 2] = 0.88
        hr_ir[mask == 3] = 0.62
        
        # Add high-frequency textures and sensor noise
        noise = np.random.normal(0, 0.05, hr_ir.shape).astype(np.float32)
        struct_noise = cv2.GaussianBlur(np.random.normal(0, 0.1, hr_ir.shape), (15, 15), 0).astype(np.float32)
        hr_ir = hr_ir + noise + struct_noise
        hr_ir = np.clip(hr_ir, 0.0, 1.0)
        
        # 6. Generate low-resolution IR (LR IR @ 200m) by 2x downsampling and blurring
        # This matches the 2x scale: 200m input -> 100m output
        lr_ir = cv2.resize(hr_ir, (self.lr_size, self.lr_size), interpolation=cv2.INTER_AREA)
        lr_ir = cv2.GaussianBlur(lr_ir, (3, 3), 0)
        
        # Convert RGB to [0, 1] float32 PyTorch-style (C, H, W)
        rgb_float = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1) # (3, H, W)
        
        # Prepare outputs (C, H, W) for single channel images
        hr_ir_out = hr_ir[np.newaxis, :, :] # (1, H, W)
        lr_ir_out = lr_ir[np.newaxis, :, :] # (1, H_lr, W_lr)
        
        return lr_ir_out, hr_ir_out, rgb_float, mask.astype(np.int64)

    def __getitem__(self, idx):
        lr_ir, hr_ir, rgb, mask = self._generate_synthetic_tile(seed=idx)
        return torch.from_numpy(lr_ir), torch.from_numpy(hr_ir), torch.from_numpy(rgb), torch.from_numpy(mask)


class LandsatSTACDownloader:
    """
    Downloads real Landsat 8/9 Level-2 imagery using Planetary Computer STAC API.
    Handles downsampling calculations to extract perfectly aligned 100m targets and 200m inputs:
    - B2, B3, B4 (RGB at 30m) downscaled by 3.3x to 100m.
    - B10 (TIRS at 30m resampled) downscaled by 3.3x to 100m (Target HR) and 6.7x to 200m (Input LR).
    """
    def __init__(self, cache_dir="./data/cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def download_landsat_crop(self, bbox, datetime_range, crop_size=512, lr_scale=2):
        """
        bbox: [min_lon, min_lat, max_lon, max_lat]
        datetime_range: "YYYY-MM-DD/YYYY-MM-DD"
        crop_size: Output high-resolution crop dimensions (typically 512 pixels representing 100m)
        """
        try:
            import pystac_client
            import planetary_computer
            import rasterio
            from rasterio.windows import from_bounds
        except ImportError:
            print("Planetary Computer and/or Rasterio not installed. Cannot use real downloader.")
            return None
            
        print("Connecting to Microsoft Planetary Computer STAC API...")
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace
        )
        
        search = catalog.search(
            collections=["landsat-c2-l2"],
            bbox=bbox,
            datetime=datetime_range,
            query={"eo:cloud_cover": {"lt": 10}},
            sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}]
        )
        
        items = search.item_collection()
        if len(items) == 0:
            print("No suitable cloud-free Landsat scenes found.")
            return None
            
        item = items[0]
        print(f"Selected scene ID: {item.id} with cloud cover {item.properties['eo:cloud_cover']}%")
        
        assets = item.assets
        band_urls = {
            "red": assets["red"].href,
            "green": assets["green"].href,
            "blue": assets["blue"].href,
            "tirs": assets["lwir11"].href
        }
        
        lon_center = (bbox[0] + bbox[2]) / 2.0
        lat_center = (bbox[1] + bbox[3]) / 2.0
        
        # 100m resolution tile of size crop_size (512x512) covers crop_size * 100 meters
        # In terms of 30m pixels, this is roughly crop_size * (100 / 30) = crop_size * 3.33 = 1707 pixels
        read_window_size = int(crop_size * 3.33)
        
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"):
            with rasterio.open(band_urls["red"]) as src_ref:
                res = src_ref.res[0]
                half_width_meters = (read_window_size / 2.0) * res
                
                from rasterio.warp import transform
                proj_coords = transform("EPSG:4326", src_ref.crs, [lon_center], [lat_center])
                px, py = proj_coords[0][0], proj_coords[1][0]
                
                window = rasterio.windows.from_bounds(
                    px - half_width_meters, py - half_width_meters,
                    px + half_width_meters, py + half_width_meters,
                    transform=src_ref.transform
                ).round()
                
                red = src_ref.read(1, window=window)
                
            with rasterio.open(band_urls["green"]) as src:
                green = src.read(1, window=window)
                
            with rasterio.open(band_urls["blue"]) as src:
                blue = src.read(1, window=window)
                
            with rasterio.open(band_urls["tirs"]) as src:
                tirs = src.read(1, window=window)
                
        # Clean up shapes to match read_window_size
        H, W = red.shape
        if H != read_window_size or W != read_window_size:
            red = cv2.resize(red, (read_window_size, read_window_size))
            green = cv2.resize(green, (read_window_size, read_window_size))
            blue = cv2.resize(blue, (read_window_size, read_window_size))
            tirs = cv2.resize(tirs, (read_window_size, read_window_size))
            
        # Downscale B2, B3, B4 by 3.33x to 100m (crop_size, crop_size)
        red_100m = cv2.resize(red, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        green_100m = cv2.resize(green, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        blue_100m = cv2.resize(blue, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        
        # Downscale B10 (TIRS) by 3.33x to 100m (crop_size, crop_size)
        tirs_100m = cv2.resize(tirs, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        
        # Normalize
        def normalize_optical(band):
            band_f = band.astype(np.float32) * 0.0000275 - 0.2
            return np.clip(band_f, 0.0, 1.0)
            
        def normalize_thermal(band):
            kelvin = band.astype(np.float32) * 0.00341802 + 149.0
            norm = (kelvin - 260.0) / (315.0 - 260.0)
            return np.clip(norm, 0.0, 1.0)
            
        r_norm = normalize_optical(red_100m)
        g_norm = normalize_optical(green_100m)
        b_norm = normalize_optical(blue_100m)
        rgb = np.stack([r_norm, g_norm, b_norm], axis=0) # (3, 100m, 100m)
        
        hr_ir = normalize_thermal(tirs_100m)
        
        # Downscale 100m IR by 2x to represent 200m Input IR
        lr_size = crop_size // lr_scale
        lr_ir = cv2.resize(hr_ir, (lr_size, lr_size), interpolation=cv2.INTER_AREA)
        
        hr_ir = hr_ir[np.newaxis, :, :] # (1, 100m, 100m)
        lr_ir = lr_ir[np.newaxis, :, :] # (1, 200m, 200m)
        
        return (
            torch.from_numpy(lr_ir.astype(np.float32)),
            torch.from_numpy(hr_ir.astype(np.float32)),
            torch.from_numpy(rgb.astype(np.float32))
        )


if __name__ == "__main__":
    dataset = SyntheticSatelliteDataset(num_samples=5, image_size=512, lr_size=256)
    lr_ir, hr_ir, rgb, mask = dataset[0]
    print("LR IR shape (200m):", lr_ir.shape) # Should be (1, 256, 256)
    print("HR IR shape (100m):", hr_ir.shape) # Should be (1, 512, 512)
    print("RGB shape (100m):", rgb.shape)     # Should be (3, 512, 512)
    print("Mask shape (100m):", mask.shape)   # Should be (512, 512)
    assert lr_ir.shape == (1, 256, 256)
    assert hr_ir.shape == (1, 512, 512)
    print("Data loader test passed successfully!")
