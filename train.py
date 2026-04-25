"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
LSP numeris: [2016600]
Variantas: OpenImages V6 (gamtos / miesto vaizdai)
Versija: 1.0

Failas: train.py
Aprašymas: Modelio mokymo ciklas su metrikų skaičiavimu.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from skimage.color import lab2rgb
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import ColorizationUNet
from dataset import create_dataloaders


# ---------------------------------------------------------------------------
# Pagalbinės funkcijos
# ---------------------------------------------------------------------------

def lab_to_rgb_image(L_norm: torch.Tensor, ab_norm: torch.Tensor) -> np.ndarray:
    """
    Konvertuoja normalizuotus L, ab tensorius į RGB numpy masyvą.

    Args:
        L_norm  : [1, H, W], reikšmės [0, 1]
        ab_norm : [2, H, W], reikšmės [-1, 1]

    Returns:
        RGB vaizdas [H, W, 3], reikšmės [0, 1]
    """
    if isinstance(L_norm, torch.Tensor):
        L_norm  = L_norm.detach().cpu().numpy()
    if isinstance(ab_norm, torch.Tensor):
        ab_norm = ab_norm.detach().cpu().numpy()

    if L_norm.ndim == 3:
        L_norm = L_norm[0]
    if ab_norm.ndim == 3:
        ab_norm = ab_norm.transpose(1, 2, 0)   # [H, W, 2]

    L  = L_norm  * 100.0   # [0, 1]   → [0, 100]
    ab = ab_norm * 127.0   # [-1, 1]  → [-128, 128]

    lab = np.concatenate([L[:, :, np.newaxis], ab], axis=2).astype(np.float32)
    ab = np.tanh(ab) * 128.0  # Atstatome į [-128, 128] diapazoną
    rgb = lab2rgb(lab)

    return np.clip(rgb, 0, 1)


def compute_metrics(
    pred_ab: torch.Tensor,
    true_ab: torch.Tensor,
    L: torch.Tensor
) -> dict:
    """
    Apskaičiuoja PSNR, SSIM, MSE metrikas batch lygyje.

    MSE  – Mean Squared Error: (1/N) * Σ(pred - true)²   → mažesnis geriau
    PSNR – Peak Signal-to-Noise Ratio (dB)                → didesnis geriau
    SSIM – Structural Similarity [0..1]                   → arčiau 1 geriau
    """
    batch_size = pred_ab.shape[0]
    mse_list, psnr_list, ssim_list = [], [], []

    for i in range(batch_size):
        pred_rgb = lab_to_rgb_image(L[i], pred_ab[i])
        true_rgb = lab_to_rgb_image(L[i], true_ab[i])

        mse  = float(np.mean((pred_rgb - true_rgb) ** 2))
        psnr = float(compare_psnr(true_rgb, pred_rgb, data_range=1.0))
        ssim = float(compare_ssim(true_rgb, pred_rgb, data_range=1.0, channel_axis=2))

        mse_list.append(mse)
        psnr_list.append(psnr)
        ssim_list.append(ssim)

    return {
        'mse':  float(np.mean(mse_list)),
        'psnr': float(np.mean(psnr_list)),
        'ssim': float(np.mean(ssim_list)),
    }


# ---------------------------------------------------------------------------
# Mokymo epocha
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> float:
    """
    Viena mokymo epocha.

    Kiekvienam batch:
    1. zero_grad()    – išvalomi gradientai
    2. forward pass   – modelis prognozuoja a*, b*
    3. loss           – MSE(prognozė, tiesa)
    4. backward()     – backpropagation
    5. step()         – svoriai atnaujinami
    """
    model.train()
    total_loss = 0.0

    progress = tqdm(loader, desc=f"Epocha {epoch:3d} [Mokymas]", leave=False)

    for batch in progress:
        L_batch  = batch['L'].to(device)
        ab_batch = batch['ab'].to(device)

        optimizer.zero_grad()
        pred_ab = model(L_batch)
        loss    = criterion(pred_ab, ab_batch)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Validacijos epocha
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> dict:
    """Validacijos epocha – gradientai neapskaičiuojami."""
    model.eval()
    total_loss = 0.0
    all_mse, all_psnr, all_ssim = [], [], []

    progress = tqdm(loader, desc=f"Epocha {epoch:3d} [Validacija]", leave=False)

    for batch in progress:
        L_batch  = batch['L'].to(device)
        ab_batch = batch['ab'].to(device)

        pred_ab  = model(L_batch)
        loss     = criterion(pred_ab, ab_batch)
        total_loss += loss.item()

        metrics = compute_metrics(pred_ab.cpu(), ab_batch.cpu(), L_batch.cpu())
        all_mse.append(metrics['mse'])
        all_psnr.append(metrics['psnr'])
        all_ssim.append(metrics['ssim'])

    return {
        'loss': total_loss / len(loader),
        'mse':  float(np.mean(all_mse)),
        'psnr': float(np.mean(all_psnr)),
        'ssim': float(np.mean(all_ssim)),
    }


# ---------------------------------------------------------------------------
# Vizualizacija
# ---------------------------------------------------------------------------

@torch.no_grad()
def save_sample_results(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    save_dir: str,
    epoch: int,
    num_samples: int = 4
) -> None:
    """
    Išsaugo palyginimo paveikslą:
      Stulpelis 1: Grayscale įvestis
      Stulpelis 2: Modelio nuspalvintas rezultatas
      Stulpelis 3: Originalas (RGB)

    Reikalavimas pagal užduoties aprašą.
    """
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    batch    = next(iter(loader))
    L_batch  = batch['L'][:num_samples].to(device)
    ab_batch = batch['ab'][:num_samples].to(device)
    pred_ab  = model(L_batch)

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes[np.newaxis, :]

    col_titles = ['Įvestis (Grayscale)', 'Modelio rezultatas', 'Originalas (RGB)']

    for i in range(num_samples):
        grayscale = L_batch[i].cpu().squeeze().numpy()
        pred_rgb  = lab_to_rgb_image(L_batch[i].cpu(), pred_ab[i].cpu())
        true_rgb  = lab_to_rgb_image(L_batch[i].cpu(), ab_batch[i].cpu())

        axes[i, 0].imshow(grayscale, cmap='gray', vmin=0, vmax=1)
        axes[i, 1].imshow(pred_rgb)
        axes[i, 2].imshow(true_rgb)

        for j, title in enumerate(col_titles):
            axes[i, j].set_title(title if i == 0 else '', fontsize=11)
            axes[i, j].axis('off')

    plt.suptitle(f'Epocha {epoch}', fontsize=13, y=1.01)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'epoch_{epoch:04d}.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=100)
    plt.close()
    print(f"    Rezultatai išsaugoti: {save_path}")


# ---------------------------------------------------------------------------
# Pagrindinis mokymo ciklas
# ---------------------------------------------------------------------------

def train(config: dict) -> None:
    """Pagrindinis mokymo ciklas."""
    print("=" * 60)
    print("  VAIZDŲ NUSPALVINIMO MODELIO MOKYMAS")
    print("CUDA available:", torch.cuda.is_available())
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Įrenginys: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print("\n  Kraunami duomenys...")
    train_loader, val_loader = create_dataloaders(
        data_dir    = config['data_dir'],
        image_size  = config['image_size'],
        batch_size  = config['batch_size'],
        val_split   = config['val_split'],
        num_workers = config['num_workers'],
    )

    print("\n  Inicializuojamas modelis...")
    model = ColorizationUNet(base_channels=config['base_channels']).to(device)
    print(f"  Parametrų skaičius: {model.count_parameters():,}")

    # Nuostolių funkcija: L1 tarp prognozuojamų ir tikrų a*, b* kanalų
    criterion = nn.L1Loss()

    # Adam optimizatorius
    optimizer = optim.Adam(
        model.parameters(),
        lr           = config['learning_rate'],
        # betas        = (0.9, 0.999),
        weight_decay = 1e-4
    )

    # Sumažina LR kai val_loss nesikeičia lr_patience epochų
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=config['lr_patience'],
        factor=0.5
    )

    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['results_dir'],    exist_ok=True)

    history       = {'train_loss': [], 'val_loss': [], 'psnr': [], 'ssim': [], 'mse': []}
    best_val_loss = float('inf')
    best_save_loss = float('inf')  # <-- naujas
    patience = 5
    counter = 0

    print(f"\n  Epochų skaičius: {config['num_epochs']}\n")
    print(f"  {'Ep':>4} | {'Mok.Loss':>9} | {'Val.Loss':>9} | {'PSNR':>7} | {'SSIM':>6} | {'MSE':>10}")
    print("  " + "-" * 58)

    for epoch in range(1, config['num_epochs'] + 1):
        t0 = time.time()

        train_loss  = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_metrics = validate(model, val_loader, criterion, device, epoch)

        scheduler.step(val_metrics['loss'])

        # Early stopping logika
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print("\nSTOP: modelis nebegerėja")
            break

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['psnr'].append(val_metrics['psnr'])
        history['ssim'].append(val_metrics['ssim'])
        history['mse'].append(val_metrics['mse'])

        elapsed = time.time() - t0
        print(
            f"  {epoch:>4} | {train_loss:>9.4f} | {val_metrics['loss']:>9.4f} | "
            f"{val_metrics['psnr']:>7.2f} | {val_metrics['ssim']:>6.4f} | "
            f"{val_metrics['mse']:>10.6f}  ({elapsed:.0f}s)"
        )

        # Išsaugome geriausią modelį
        if val_metrics['loss'] < best_save_loss:
            best_save_loss = val_metrics['loss']
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss':             val_metrics['loss'],
                'val_psnr':             val_metrics['psnr'],
                'val_ssim':             val_metrics['ssim'],
                'val_mse':              val_metrics['mse'],
                'config':               config,
            }, os.path.join(config['checkpoint_dir'], 'best_model.pth'))
            print(f"    ✓ Išsaugotas geriausias modelis (val_loss={best_val_loss:.4f})")

        # Vizualiniai rezultatai
        if epoch % config['save_samples_every'] == 0 or epoch == 1:
            save_sample_results(model, val_loader, device, config['results_dir'], epoch)

    plot_training_history(history, config['results_dir'])

    print("\n  Mokymas baigtas!")
    print(f"  Geriausias val_loss : {best_val_loss:.4f}")
    print(f"  Geriausias PSNR     : {max(history['psnr']):.2f} dB")
    print(f"  Geriausias SSIM     : {max(history['ssim']):.4f}")


def plot_training_history(history: dict, save_dir: str) -> None:
    """Nubraižo mokymo grafikus ir išsaugo."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = range(1, len(history['train_loss']) + 1)

    axes[0, 0].plot(epochs, history['train_loss'], label='Mokymas')
    axes[0, 0].plot(epochs, history['val_loss'],   label='Validacija')
    axes[0, 0].set_title('Loss per epochą')
    axes[0, 0].set_xlabel('Epocha')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(epochs, history['psnr'], color='green')
    axes[0, 1].set_title('PSNR dB (↑ geriau)')
    axes[0, 1].set_xlabel('Epocha')
    axes[0, 1].set_ylabel('dB')
    axes[0, 1].grid(True)

    axes[1, 0].plot(epochs, history['ssim'], color='orange')
    axes[1, 0].set_title('SSIM (↑ geriau)')
    axes[1, 0].set_xlabel('Epocha')
    axes[1, 0].set_ylabel('SSIM')
    axes[1, 0].grid(True)

    axes[1, 1].plot(epochs, history['mse'], color='red')
    axes[1, 1].set_title('MSE (↓ geriau)')
    axes[1, 1].set_xlabel('Epocha')
    axes[1, 1].set_ylabel('MSE')
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=100)
    plt.close()
    print(f"\n  Grafikai išsaugoti: {save_dir}/training_history.png")


# ---------------------------------------------------------------------------
# Konfigūracija ir paleidimas
# ---------------------------------------------------------------------------

if __name__ == '__main__':

    CONFIG = {
        'data_dir'          : './data/images',  # Aplankas su nuotraukomis
        'image_size'        : 256,              # px (kvadratas)
        'val_split'         : 0.2,              # 20% validacijai
        'num_workers'       : 2,

        'base_channels'     : 64,               # U-Net pradinis kanalų sk.

        'batch_size'        : 16,
        'num_epochs'        : 20,
        'learning_rate'     : 1e-4,
        'lr_patience'       : 5,

        'checkpoint_dir'    : './checkpoints',
        'results_dir'       : './results',
        'save_samples_every': 5,
    }

    train(CONFIG)
