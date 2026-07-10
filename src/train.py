import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

from src.data_loader import SyntheticSatelliteDataset
from src.super_resolution import IRSuperResolutionNet
from src.colorization import IRToRGBGenerator, VGGPerceptualLoss, Discriminator
from src.semantic_constraints import SemanticSegmenter, SemanticConstraintLoss, PhysicsInformedLoss
from src.metrics import compute_psnr, compute_ssim, FIDCalculator

class UncertaintyLossWrapper(nn.Module):
    """
    Learns task weights dynamically using uncertainty weighting for multitask learning.
    Adapts parameters to balance L1, Perceptual, Semantic, Physics, and Adversarial losses.
    """
    def __init__(self, num_tasks=5):
        super(UncertaintyLossWrapper, self).__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        
    def forward(self, losses):
        total_loss = 0.0
        weighted_losses = {}
        for i, (name, loss) in enumerate(losses.items()):
            precision = torch.exp(-self.log_vars[i])
            # regularized uncertainty weighted loss
            weighted_loss = precision * loss + self.log_vars[i]
            total_loss += weighted_loss
            weighted_losses[name] = loss.item()
            weighted_losses[f"{name}_weighted"] = weighted_loss.item()
        return total_loss, weighted_losses

def gpu_augment(lr_ir, hr_ir, rgb, mask):
    """
    On-GPU data augmentations that run in parallel.
    Maintains spatial alignment across all tensors.
    """
    # 1. Random Horizontal Flip
    if torch.rand(1).item() > 0.5:
        lr_ir = torch.flip(lr_ir, dims=[3])
        hr_ir = torch.flip(hr_ir, dims=[3])
        rgb = torch.flip(rgb, dims=[3])
        mask = torch.flip(mask, dims=[2])
        
    # 2. Random Vertical Flip
    if torch.rand(1).item() > 0.5:
        lr_ir = torch.flip(lr_ir, dims=[2])
        hr_ir = torch.flip(hr_ir, dims=[2])
        rgb = torch.flip(rgb, dims=[2])
        mask = torch.flip(mask, dims=[1])
        
    # 3. Random 90-degree Rotation
    rot_k = torch.randint(0, 4, (1,)).item()
    if rot_k > 0:
        lr_ir = torch.rot90(lr_ir, rot_k, [2, 3])
        hr_ir = torch.rot90(hr_ir, rot_k, [2, 3])
        rgb = torch.rot90(rgb, rot_k, [2, 3])
        mask = torch.rot90(mask, rot_k, [1, 2])
        
    # 4. Input Sensor Noise
    if torch.rand(1).item() > 0.3:
        noise = torch.randn_like(lr_ir) * 0.01
        lr_ir = torch.clamp(lr_ir + noise, 0.0, 1.0)
        
    return lr_ir, hr_ir, rgb, mask

def train_pipeline(epochs=5, batch_size=2, lr=1e-4, device=None, save_dir="./checkpoints"):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"Training pipeline running on device: {device}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Datasets & Loaders
    # Pin memory for faster CPU-to-GPU data transfer
    train_dataset = SyntheticSatelliteDataset(num_samples=40, image_size=512, lr_size=256)
    val_dataset = SyntheticSatelliteDataset(num_samples=10, image_size=512, lr_size=256)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    
    # 2. Instantiate Models
    sr_model = IRSuperResolutionNet(upscale_factor=2).to(device)
    color_model = IRToRGBGenerator().to(device)
    seg_model = SemanticSegmenter().to(device)
    disc_model = Discriminator(in_channels=4).to(device) # 1 (TIR) + 3 (RGB) = 4
    
    # 3. Dynamic Uncertainty Loss Weighting
    try:
        perceptual_loss_fn = VGGPerceptualLoss().to(device)
        use_perceptual = True
        num_tasks = 5
    except Exception:
        print("Perceptual loss unavailable (offline mode). Falling back to pure L1, Semantic, and Physics losses.")
        use_perceptual = False
        num_tasks = 4
        
    loss_wrapper = UncertaintyLossWrapper(num_tasks=num_tasks).to(device)
    
    # 4. Optimizers
    optimizer_sr = optim.Adam(sr_model.parameters(), lr=lr)
    optimizer_color = optim.Adam(list(color_model.parameters()) + list(loss_wrapper.parameters()), lr=lr)
    optimizer_seg = optim.Adam(seg_model.parameters(), lr=lr)
    optimizer_disc = optim.Adam(disc_model.parameters(), lr=lr)
    
    # 5. Loss Functions
    l1_loss_fn = nn.L1Loss()
    ce_loss_fn = nn.CrossEntropyLoss()
    semantic_loss_fn = SemanticConstraintLoss().to(device)
    physics_loss_fn = PhysicsInformedLoss().to(device)
    
    fid_calc = FIDCalculator(device=device)
    
    # Mixed-Precision GradScalers
    use_amp = device.type == "cuda"
    scaler_sr = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler_color = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler_seg = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler_disc = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    # 6. Training Loop
    history = {
        "train_loss_sr": [], "train_loss_color": [], "train_loss_seg": [], "train_loss_sem": [], "train_loss_physics": [],
        "val_psnr": [], "val_ssim": [], "val_fid": []
    }
    
    for epoch in range(1, epochs + 1):
        sr_model.train()
        color_model.train()
        seg_model.train()
        disc_model.train()
        
        epoch_sr_loss = 0.0
        epoch_color_loss = 0.0
        epoch_seg_loss = 0.0
        epoch_sem_loss = 0.0
        epoch_phys_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for lr_ir, hr_ir, rgb, mask in loop:
            # Move to device and apply GPU augmentations
            lr_ir = lr_ir.to(device)
            hr_ir = hr_ir.to(device)
            rgb = rgb.to(device)
            mask = mask.to(device)
            
            lr_ir, hr_ir, rgb, mask = gpu_augment(lr_ir, hr_ir, rgb, mask)
            
            # --- STEP 1: Super Resolution (200m -> 100m) ---
            optimizer_sr.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                sr_ir = sr_model(lr_ir)
                loss_sr = l1_loss_fn(sr_ir, hr_ir)
            scaler_sr.scale(loss_sr).backward()
            scaler_sr.step(optimizer_sr)
            scaler_sr.update()
            
            sr_ir_detached = sr_ir.detach()
            
            # --- STEP 2: Conditional GAN Discriminator Update ---
            optimizer_disc.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                # Real pair
                d_real = disc_model(sr_ir_detached, rgb)
                loss_d_real = torch.mean((d_real - 1.0) ** 2) # LSGAN loss
                
                # Fake pair
                gen_rgb_temp = color_model(sr_ir_detached)
                d_fake = disc_model(sr_ir_detached, gen_rgb_temp.detach())
                loss_d_fake = torch.mean((d_fake - 0.0) ** 2)
                
                loss_disc = 0.5 * (loss_d_real + loss_d_fake)
            scaler_disc.scale(loss_disc).backward()
            scaler_disc.step(optimizer_disc)
            scaler_disc.update()
            
            # --- STEP 3: Generator / Colorization Update (Multi-Task) ---
            optimizer_color.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                gen_rgb = color_model(sr_ir_detached)
                
                # Losses
                loss_rec = l1_loss_fn(gen_rgb, rgb)
                
                seg_logits = seg_model(sr_ir_detached)
                seg_probs = F.softmax(seg_logits, dim=1)
                
                loss_sem = semantic_loss_fn(gen_rgb, seg_probs)
                loss_physics = physics_loss_fn(gen_rgb, hr_ir, seg_probs)
                
                # Generator adversarial loss
                d_fake_for_g = disc_model(sr_ir_detached, gen_rgb)
                loss_g_adv = torch.mean((d_fake_for_g - 1.0) ** 2)
                
                # Compile dictionary of losses to be weighted dynamically
                loss_dict = {
                    "rec": loss_rec * 100.0,
                    "sem": loss_sem * 5.0,
                    "phys": loss_physics * 2.0,
                    "adv": loss_g_adv * 1.0
                }
                
                if use_perceptual:
                    loss_per = perceptual_loss_fn(gen_rgb, rgb)
                    loss_dict["per"] = loss_per * 10.0
                    
                # Compute dynamically weighted loss
                loss_color_total, weighted_losses = loss_wrapper(loss_dict)
                
            scaler_color.scale(loss_color_total).backward()
            scaler_color.step(optimizer_color)
            scaler_color.update()
            
            # --- STEP 4: Segmentation ---
            optimizer_seg.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                seg_logits_for_train = seg_model(sr_ir_detached)
                loss_seg = ce_loss_fn(seg_logits_for_train, mask)
            scaler_seg.scale(loss_seg).backward()
            scaler_seg.step(optimizer_seg)
            scaler_seg.update()
            
            # Log progress
            epoch_sr_loss += loss_sr.item()
            epoch_color_loss += weighted_losses["rec"]
            epoch_seg_loss += loss_seg.item()
            epoch_sem_loss += weighted_losses["sem"]
            epoch_phys_loss += weighted_losses["phys"]
            
            loop.set_postfix({
                "SR": f"{loss_sr.item():.4f}",
                "Col_Rec": f"{weighted_losses['rec']/100.0:.4f}",
                "Phys": f"{weighted_losses['phys']/2.0:.4f}",
                "Seg": f"{loss_seg.item():.4f}"
            })
            
        num_batches = len(train_loader)
        history["train_loss_sr"].append(epoch_sr_loss / num_batches)
        history["train_loss_color"].append(epoch_color_loss / num_batches)
        history["train_loss_seg"].append(epoch_seg_loss / num_batches)
        history["train_loss_sem"].append(epoch_sem_loss / num_batches)
        history["train_loss_physics"].append(epoch_phys_loss / num_batches)
        
        # --- VALIDATION STEP ---
        sr_model.eval()
        color_model.eval()
        seg_model.eval()
        
        val_psnrs = []
        val_ssims = []
        all_real_rgb = []
        all_gen_rgb = []
        
        with torch.no_grad():
            for lr_ir, hr_ir, rgb, _ in val_loader:
                lr_ir = lr_ir.to(device)
                rgb = rgb.to(device)
                
                with torch.cuda.amp.autocast(enabled=use_amp):
                    sr_ir = sr_model(lr_ir)
                    gen_rgb = color_model(sr_ir)
                
                for b in range(rgb.shape[0]):
                    real_np = rgb[b].cpu().numpy().transpose(1, 2, 0)
                    gen_np = gen_rgb[b].cpu().numpy().transpose(1, 2, 0)
                    
                    val_psnrs.append(compute_psnr(real_np, gen_np))
                    val_ssims.append(compute_ssim(real_np, gen_np))
                    
                all_real_rgb.append(rgb.cpu())
                all_gen_rgb.append(gen_rgb.cpu())
                
        all_real_rgb = torch.cat(all_real_rgb, dim=0).to(device)
        all_gen_rgb = torch.cat(all_gen_rgb, dim=0).to(device)
        
        val_fid = fid_calc.calculate_fid(all_real_rgb, all_gen_rgb)
        
        mean_psnr = np.mean(val_psnrs)
        mean_ssim = np.mean(val_ssims)
        
        history["val_psnr"].append(mean_psnr)
        history["val_ssim"].append(mean_ssim)
        history["val_fid"].append(val_fid)
        
        print(f"\n--- Epoch {epoch} Metrics ---")
        print(f"Validation PSNR: {mean_psnr:.2f} dB")
        print(f"Validation SSIM: {mean_ssim:.4f}")
        print(f"Validation FID:  {val_fid:.2f}")
        print("----------------------------\n")
        
        torch.save(sr_model.state_dict(), os.path.join(save_dir, "sr_model_latest.pth"))
        torch.save(color_model.state_dict(), os.path.join(save_dir, "color_model_latest.pth"))
        torch.save(seg_model.state_dict(), os.path.join(save_dir, "seg_model_latest.pth"))
        torch.save(disc_model.state_dict(), os.path.join(save_dir, "disc_model_latest.pth"))
        
    return sr_model, color_model, seg_model, history

if __name__ == "__main__":
    print("Testing training module with physics loss...")
    train_pipeline(epochs=1, batch_size=2, save_dir="./checkpoints_test")
    print("Training test complete!")
