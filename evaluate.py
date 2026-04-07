"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
LSP numeris: [2016600]
Variantas: OpenImages V6 (gamtos / miesto vaizdai)
Versija: 1.0

Failas: evaluate.py
Aprašymas: Išsaugoto modelio įvertinimas ant testinės aibės.
           Apskaičiuoja PSNR, SSIM, MSE ir išsaugo vizualinius rezultatus.
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from tqdm import tqdm

from model import ColorizationUNet
from dataset import create_dataloaders
from train import lab_to_rgb_image, compute_metrics


def evaluate_model(
    checkpoint_path: str,
    data_dir: str,
    results_dir: str = './eval_results',
    image_size: int = 256,
    batch_size: int = 8,
    num_visual_samples: int = 6,
) -> dict:
    """
    Pilnas modelio įvertinimas ant testinės aibės.

    Funkcija:
    1. Įkelia išsaugotą modelio checkpoint
    2. Paleidžia inferenciją ant visos testinės aibės
    3. Apskaičiuoja PSNR, SSIM, MSE metrikas
    4. Išsaugo vizualinius rezultatus (grayscale / rezultatas / originalas)

    Args:
        checkpoint_path : kelias iki .pth failo
        data_dir        : aplankas su nuotraukomis
        results_dir     : kur išsaugoti rezultatus
        image_size      : paveikslėlių dydis
        batch_size      : batch dydis
        num_visual_samples : kiek vizualių pavyzdžių išsaugoti

    Returns:
        dict su galutinėmis metrikomis
    """
    os.makedirs(results_dir, exist_ok=True)

    # --- Įrenginys ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Naudojamas įrenginys: {device}\n")

    # --- Įkeliamas modelis iš checkpoint ---
    print(f"Įkeliamas checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint.get('config', {})
    base_channels = config.get('base_channels', 64)

    model = ColorizationUNet(base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    saved_epoch = checkpoint.get('epoch', '?')
    print(f"  Checkpoint epocha : {saved_epoch}")
    print(f"  Val. loss         : {checkpoint.get('val_loss', '?'):.4f}")
    print(f"  Parametrų sk.     : {model.count_parameters():,}\n")

    # --- Duomenys ---
    _, val_loader = create_dataloaders(
        data_dir   = data_dir,
        image_size = image_size,
        batch_size = batch_size,
        val_split  = 0.2,
    )

    # --- Metrikų skaičiavimas ant visos validacijos/testinės aibės ---
    print("Skaičiuojamos metrikos testinėje aibėje...")
    all_mse, all_psnr, all_ssim = [], [], []
    visual_batches = []  # Saugome kelis batchus vizualizacijai

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader)):
            L_batch  = batch['L'].to(device)
            ab_batch = batch['ab'].to(device)

            pred_ab = model(L_batch)

            # Metrikų skaičiavimas
            metrics = compute_metrics(pred_ab.cpu(), ab_batch.cpu(), L_batch.cpu())
            all_mse.append(metrics['mse'])
            all_psnr.append(metrics['psnr'])
            all_ssim.append(metrics['ssim'])

            # Saugome pirmus kelis batchus vizualizacijai
            if batch_idx < 2:
                visual_batches.append({
                    'L':       L_batch.cpu(),
                    'ab_true': ab_batch.cpu(),
                    'ab_pred': pred_ab.cpu(),
                })

    # --- Galutinės metrikos ---
    final_metrics = {
        'MSE':  float(np.mean(all_mse)),
        'PSNR': float(np.mean(all_psnr)),
        'SSIM': float(np.mean(all_ssim)),
        'PSNR_std': float(np.std(all_psnr)),
        'SSIM_std': float(np.std(all_ssim)),
    }

    print("\n" + "=" * 50)
    print("  GALUTINIAI REZULTATAI (testinė aibė)")
    print("=" * 50)
    print(f"  MSE  : {final_metrics['MSE']:.6f}  (kuo mažesnis, tuo geriau)")
    print(f"  PSNR : {final_metrics['PSNR']:.2f} ± {final_metrics['PSNR_std']:.2f} dB  (kuo didesnis, tuo geriau)")
    print(f"  SSIM : {final_metrics['SSIM']:.4f} ± {final_metrics['SSIM_std']:.4f}    (kuo arčiau 1, tuo geriau)")
    print("=" * 50)

    # Metrikos interpretacija
    psnr_val = final_metrics['PSNR']
    if psnr_val >= 35:
        quality = "Puikus"
    elif psnr_val >= 28:
        quality = "Geras"
    elif psnr_val >= 22:
        quality = "Patenkinamas"
    else:
        quality = "Prastesnis (reikia tobulinti)"
    print(f"  Kokybės įvertinimas: {quality}")
    print()

    # --- Vizualiniai rezultatai ---
    print(f"Saugomi vizualiniai rezultatai ({num_visual_samples} pavyzdžiai)...")
    save_visual_comparison(
        visual_batches, results_dir, num_visual_samples
    )

    # --- Metrikų baro diagrama ---
    save_metrics_chart(final_metrics, results_dir)

    # --- Tekstinis ataskaitos failas ---
    save_text_report(final_metrics, checkpoint, results_dir)

    return final_metrics


def save_visual_comparison(
    visual_batches: list,
    save_dir: str,
    num_samples: int
) -> None:
    """
    Išsaugo lyginamąjį paveikslą su trimis stulpeliais:
    - Kairė: Grayscale įvestis
    - Vidurys: Modelio nuspalvintas rezultatas
    - Dešinė: Originalas

    Tai yra privalomas reikalavimas pagal užduoties aprašą.
    """
    samples_collected = []

    for b in visual_batches:
        n = b['L'].shape[0]
        for i in range(n):
            if len(samples_collected) >= num_samples:
                break
            samples_collected.append({
                'L':       b['L'][i],
                'ab_true': b['ab_true'][i],
                'ab_pred': b['ab_pred'][i],
            })
        if len(samples_collected) >= num_samples:
            break

    n = len(samples_collected)
    fig = plt.figure(figsize=(13, 4.5 * n))
    gs  = gridspec.GridSpec(n, 3, figure=fig, hspace=0.3, wspace=0.05)

    col_labels = ['Įvestis (Grayscale)', 'Modelio rezultatas', 'Originalas (RGB)']

    for row, sample in enumerate(samples_collected):
        grayscale = sample['L'].squeeze().numpy()
        pred_rgb  = lab_to_rgb_image(sample['L'], sample['ab_pred'])
        true_rgb  = lab_to_rgb_image(sample['L'], sample['ab_true'])

        # Skaičiuojame metrikas šiam pavyzdžiui
        psnr_val = compare_psnr(true_rgb, pred_rgb, data_range=1.0)
        ssim_val = compare_ssim(true_rgb, pred_rgb, data_range=1.0, channel_axis=2)
        mse_val  = np.mean((pred_rgb - true_rgb) ** 2)

        images = [grayscale, pred_rgb, true_rgb]
        cmaps  = ['gray', None, None]

        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(images[col], cmap=cmaps[col], vmin=0 if col==0 else None, vmax=1 if col==0 else None)
            if row == 0:
                ax.set_title(col_labels[col], fontsize=12, fontweight='bold', pad=8)
            ax.axis('off')

            # Prie rezultato pridedame metrikas
            if col == 1:
                ax.set_xlabel(
                    f"PSNR: {psnr_val:.2f} dB  |  SSIM: {ssim_val:.4f}  |  MSE: {mse_val:.5f}",
                    fontsize=9, labelpad=4
                )

    plt.suptitle('Vaizdų nuspalvinimo rezultatai', fontsize=14, y=1.01)

    save_path = os.path.join(save_dir, 'visual_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=120)
    plt.close()
    print(f"  Vizualūs rezultatai išsaugoti: {save_path}")


def save_metrics_chart(metrics: dict, save_dir: str) -> None:
    """Išsaugo metrikų santraukos diagramą."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    # MSE
    axes[0].bar(['MSE'], [metrics['MSE']], color='steelblue', width=0.4)
    axes[0].set_title('MSE (↓ geriau)')
    axes[0].set_ylabel('Reikšmė')
    axes[0].text(0, metrics['MSE'] * 1.02, f"{metrics['MSE']:.6f}", ha='center', fontsize=10)

    # PSNR
    axes[1].bar(['PSNR'], [metrics['PSNR']], color='green', width=0.4)
    axes[1].errorbar(['PSNR'], [metrics['PSNR']], yerr=[metrics['PSNR_std']], fmt='none', color='black', capsize=6)
    axes[1].set_title('PSNR dB (↑ geriau)')
    axes[1].set_ylabel('dB')
    axes[1].text(0, metrics['PSNR'] * 1.02, f"{metrics['PSNR']:.2f} dB", ha='center', fontsize=10)

    # SSIM
    axes[2].bar(['SSIM'], [metrics['SSIM']], color='orange', width=0.4)
    axes[2].errorbar(['SSIM'], [metrics['SSIM']], yerr=[metrics['SSIM_std']], fmt='none', color='black', capsize=6)
    axes[2].set_ylim(0, 1)
    axes[2].set_title('SSIM (↑ geriau, max=1)')
    axes[2].set_ylabel('Reikšmė')
    axes[2].text(0, metrics['SSIM'] + 0.03, f"{metrics['SSIM']:.4f}", ha='center', fontsize=10)

    plt.suptitle('Testinės aibės metrikos', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_chart.png'), dpi=100)
    plt.close()


def save_text_report(metrics: dict, checkpoint: dict, save_dir: str) -> None:
    """Išsaugo tekstinę ataskaitą."""
    report_path = os.path.join(save_dir, 'evaluation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("VAIZDŲ NUSPALVINIMO MODELIO ĮVERTINIMAS\n")
        f.write("=" * 45 + "\n\n")
        f.write(f"Checkpoint epocha : {checkpoint.get('epoch', '?')}\n")
        f.write(f"Val. Loss         : {checkpoint.get('val_loss', '?'):.4f}\n\n")
        f.write("TESTINĖS AIBĖS METRIKOS:\n")
        f.write(f"  MSE  = {metrics['MSE']:.6f}\n")
        f.write(f"  PSNR = {metrics['PSNR']:.2f} ± {metrics['PSNR_std']:.2f} dB\n")
        f.write(f"  SSIM = {metrics['SSIM']:.4f} ± {metrics['SSIM_std']:.4f}\n\n")
        f.write("METRIKŲ PAAIŠKINIMAS:\n")
        f.write("  MSE  : Mean Squared Error - kuo mažesnis, tuo geriau\n")
        f.write("  PSNR : Peak Signal-to-Noise Ratio - kuo didesnis, tuo geriau\n")
        f.write("         30+ dB = geras, 35+ dB = puikus\n")
        f.write("  SSIM : Structural Similarity - kuo arčiau 1, tuo geriau\n")
    print(f"  Ataskaita išsaugota: {report_path}")


# ---------------------------------------------------------------------------
# Nuotraukos iš dėstytojo (atsiskaitymo metu)
# ---------------------------------------------------------------------------

def colorize_single_image(
    image_path: str,
    checkpoint_path: str,
    output_path: str = None,
    image_size: int = 256,
) -> np.ndarray:
    """
    Nuspalvina vieną nuotrauką (pvz. gautą iš dėstytojo atsiskaitymo metu).

    Args:
        image_path      : kelias iki grayscale nuotraukos
        checkpoint_path : kelias iki modelio checkpoint
        output_path     : kur išsaugoti rezultatą (None = nesaugo)
        image_size      : dydis, kuriam buvo trenirūotas modelis

    Returns:
        RGB numpy masyvas [H, W, 3]
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Įkeliamas modelis
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ColorizationUNet(base_channels=checkpoint.get('config', {}).get('base_channels', 64))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Nuotraukos paruošimas
    img = Image.open(image_path).convert('RGB').resize((image_size, image_size))
    img_np = np.array(img, dtype=np.float32) / 255.0

    # Į Lab
    img_lab = rgb2lab(img_np).astype(np.float32)
    L_norm  = torch.from_numpy(img_lab[:, :, 0:1] / 100.0).permute(2, 0, 1).unsqueeze(0).to(device)

    # Inferencija
    with torch.no_grad():
        pred_ab = model(L_norm)

    # Rezultatas
    result_rgb = lab_to_rgb_image(L_norm[0].cpu(), pred_ab[0].cpu())

    if output_path:
        result_pil = Image.fromarray((result_rgb * 255).astype(np.uint8))
        result_pil.save(output_path)
        print(f"Nuspalvintas vaizdas išsaugotas: {output_path}")

    return result_rgb


# ---------------------------------------------------------------------------
# Paleidimas
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Modelio įvertinimas')
    parser.add_argument('--checkpoint', default='./checkpoints/best_model.pth')
    parser.add_argument('--data_dir',   default='./data/images')
    parser.add_argument('--results_dir',default='./eval_results')
    parser.add_argument('--image_size', type=int, default=256)
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path  = args.checkpoint,
        data_dir         = args.data_dir,
        results_dir      = args.results_dir,
        image_size       = args.image_size,
    )
