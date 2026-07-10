import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.data_loader import SyntheticSatelliteDataset
from src.super_resolution import IRSuperResolutionNet
from src.colorization import IRToRGBGenerator
from src.semantic_constraints import SemanticSegmenter, PostProcessingGuard
from src.metrics import compute_psnr, compute_ssim, FIDCalculator, LatencyTracker

def evaluate_pipeline(checkpoint_dir="./checkpoints", save_dir="./results", device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"Evaluating pipeline using device: {device}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Load Data (Input LR: 256x256 @ 200m, Target HR: 512x512 @ 100m)
    val_dataset = SyntheticSatelliteDataset(num_samples=15, image_size=512, lr_size=256)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 2. Instantiate and Load Models
    sr_model = IRSuperResolutionNet(upscale_factor=2).to(device)
    color_model = IRToRGBGenerator().to(device)
    seg_model = SemanticSegmenter().to(device)
    
    sr_path = os.path.join(checkpoint_dir, "sr_model_latest.pth")
    color_path = os.path.join(checkpoint_dir, "color_model_latest.pth")
    seg_path = os.path.join(checkpoint_dir, "seg_model_latest.pth")
    
    if os.path.exists(sr_path) and os.path.exists(color_path) and os.path.exists(seg_path):
        sr_model.load_state_dict(torch.load(sr_path, map_location=device))
        color_model.load_state_dict(torch.load(color_path, map_location=device))
        seg_model.load_state_dict(torch.load(seg_path, map_location=device))
        print("Successfully loaded model checkpoints.")
    else:
        print("WARNING: Checkpoints not found. Evaluating with randomly initialized weights (inference framework demo).")
        
    sr_model.eval()
    color_model.eval()
    seg_model.eval()
    
    # 3. Setup Guard and Trackers
    guard = PostProcessingGuard(water_thresh=0.7, veg_thresh=0.7)
    latency_tracker = LatencyTracker()
    fid_calc = FIDCalculator(device=device)
    
    # 4. Metrics lists
    psnrs_raw = []
    ssims_raw = []
    psnrs_guarded = []
    ssims_guarded = []
    
    all_real_rgb = []
    all_raw_rgb = []
    all_guarded_rgb = []
    
    print("\nRunning inference over validation tiles...")
    with torch.no_grad():
        for i, (lr_ir, hr_ir, rgb, mask) in enumerate(val_loader):
            lr_ir = lr_ir.to(device)
            hr_ir = hr_ir.to(device)
            rgb = rgb.to(device)
            
            latency_tracker.start()
            
            # --- Inference Step ---
            sr_ir = sr_model(lr_ir)
            gen_rgb = color_model(sr_ir)
            seg_logits = seg_model(sr_ir)
            
            latency_tracker.stop()
            
            # Compute probabilities
            seg_probs = F.softmax(seg_logits, dim=1)
            
            # Apply semantic guard
            guarded_rgb = guard.apply_guard(gen_rgb, seg_probs)
            
            # --- Compile Metrics ---
            real_np = rgb[0].cpu().numpy().transpose(1, 2, 0)
            raw_np = gen_rgb[0].cpu().numpy().transpose(1, 2, 0)
            guarded_np = guarded_rgb[0].cpu().numpy().transpose(1, 2, 0)
            
            psnrs_raw.append(compute_psnr(real_np, raw_np))
            ssims_raw.append(compute_ssim(real_np, raw_np))
            
            psnrs_guarded.append(compute_psnr(real_np, guarded_np))
            ssims_guarded.append(compute_ssim(real_np, guarded_np))
            
            all_real_rgb.append(rgb.cpu())
            all_raw_rgb.append(gen_rgb.cpu())
            all_guarded_rgb.append(guarded_rgb.cpu())
            
            # Save visual inspection figure for the first 3 samples
            if i < 3:
                lr_ir_vis = lr_ir[0, 0].cpu().numpy()
                sr_ir_vis = sr_ir[0, 0].cpu().numpy()
                mask_vis = torch.argmax(seg_probs[0], dim=0).cpu().numpy()
                
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                
                # Raw low-res input (200m)
                axes[0, 0].imshow(lr_ir_vis, cmap='gray')
                axes[0, 0].set_title(f"1. Low-Res IR Input (256x256 @ 200m)")
                axes[0, 0].axis('off')
                
                # Super-resolved IR (100m)
                axes[0, 1].imshow(sr_ir_vis, cmap='gray')
                axes[0, 1].set_title("2. Enhanced IR (512x512 @ 100m)")
                axes[0, 1].axis('off')
                
                # Land cover mask
                axes[0, 2].imshow(mask_vis, cmap='tab10', vmin=0, vmax=3)
                axes[0, 2].set_title("3. Predicted Land-Cover Mask")
                axes[0, 2].axis('off')
                
                # Raw colorized
                axes[1, 0].imshow(raw_np)
                axes[1, 0].set_title(f"4. Raw Colorized @ 100m\n(PSNR: {psnrs_raw[-1]:.2f} dB)")
                axes[1, 0].axis('off')
                
                # Guarded colorized
                axes[1, 1].imshow(guarded_np)
                axes[1, 1].set_title(f"5. Physics Guarded Colorized @ 100m\n(PSNR: {psnrs_guarded[-1]:.2f} dB)")
                axes[1, 1].axis('off')
                
                # Ground truth RGB
                axes[1, 2].imshow(real_np)
                axes[1, 2].set_title("6. Ground Truth RGB (100m)")
                axes[1, 2].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"tile_comparison_{i+1}.png"), dpi=150)
                plt.close()
                print(f"Saved visualization: {save_dir}/tile_comparison_{i+1}.png")
                
    # --- Compute Final Distributions ---
    all_real_rgb = torch.cat(all_real_rgb, dim=0).to(device)
    all_raw_rgb = torch.cat(all_raw_rgb, dim=0).to(device)
    all_guarded_rgb = torch.cat(all_guarded_rgb, dim=0).to(device)
    
    fid_raw = fid_calc.calculate_fid(all_real_rgb, all_raw_rgb)
    fid_guarded = fid_calc.calculate_fid(all_real_rgb, all_guarded_rgb)
    
    print("\n================ EVALUATION SUMMARY ================")
    latency_tracker.report(tile_size=(512, 512))
    
    print("\n--- Model Reconstruction Quality ---")
    print(f"Raw Colorization Model:")
    print(f"  PSNR: {np.mean(psnrs_raw):.2f} dB")
    print(f"  SSIM: {np.mean(ssims_raw):.4f}")
    print(f"  FID:  {fid_raw:.2f}")
    
    print(f"\nGuarded Colorization (With Physics Post-Processing):")
    print(f"  PSNR: {np.mean(psnrs_guarded):.2f} dB")
    print(f"  SSIM: {np.mean(ssims_guarded):.4f}")
    print(f"  FID:  {fid_guarded:.2f}")
    print("====================================================\n")
    
    # Save statistics report
    with open(os.path.join(save_dir, "evaluation_report.txt"), "w") as f:
        f.write("Satellite IR Image Enhancement & Colorization Evaluation Report\n")
        f.write("==============================================================\n")
        f.write(f"Average Inference Latency: {latency_tracker.get_average_latency()*1000:.2f} ms per 512x512 tile\n")
        f.write(f"Average Throughput: {1.0/latency_tracker.get_average_latency():.2f} tiles/second\n\n")
        f.write("Raw Colorization Model:\n")
        f.write(f"  PSNR: {np.mean(psnrs_raw):.2f} dB\n")
        f.write(f"  SSIM: {np.mean(ssims_raw):.4f}\n")
        f.write(f"  FID:  {fid_raw:.2f}\n\n")
        f.write("Guarded Colorization (With Physics Post-Processing):\n")
        f.write(f"  PSNR: {np.mean(psnrs_guarded):.2f} dB\n")
        f.write(f"  SSIM: {np.mean(ssims_guarded):.4f}\n")
        f.write(f"  FID:  {fid_guarded:.2f}\n")
        
    print(f"Saved evaluation report: {save_dir}/evaluation_report.txt")
    
    return {
        "psnr_raw": np.mean(psnrs_raw),
        "ssim_raw": np.mean(ssims_raw),
        "fid_raw": fid_raw,
        "psnr_guarded": np.mean(psnrs_guarded),
        "ssim_guarded": np.mean(ssims_guarded),
        "fid_guarded": fid_guarded,
        "latency_ms": latency_tracker.get_average_latency() * 1000
    }

if __name__ == "__main__":
    evaluate_pipeline(checkpoint_dir="./checkpoints_test", save_dir="./results_test")
