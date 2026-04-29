"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
LSP numeris: [2016600]
Variantas: OpenImages V6 (gamtos / miesto vaizdai)
Versija: 1.0

Failas: dataset.py
Aprašymas: Duomenų įkėlimas ir paruošimas mokymui.
"""

import os
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ColorizationDataset(Dataset):
    """
    Duomenų rinkinys vaizdų nuspalvinimui.

    Kaip veikia:
    1. Įkeliama RGB nuotrauka
    2. Konvertuojama į L*a*b* spalvų erdvę
    3. L kanalas (grayscale) → modelio įvestis
    4. a*, b* kanalai (spalvos) → modelio išvestis (tai ką modelis turi nuspėti)

    Kodėl L*a*b*, o ne RGB?
    - L kanalas atitinka žmogaus akies suvokimą (ryškumas)
    - a* ir b* kanalai koduoja spalvą atskirai nuo ryškumo
    - Modeliui lengviau: išvestis yra tik 2 kanalai, o ne 3
    - a* ir b* reikšmės yra [-128, 127], jas normalizuojame į [-1, 1]
    """

    def __init__(self, image_dir: str, image_size: int = 256, augment: bool = True):
        """
        Args:
            image_dir: kelias iki aplanko su nuotraukomis
            image_size: nuotraukų dydis (kvadratas, pvz. 256x256)
            augment: ar naudoti duomenų augmentaciją (tik mokymui)
        """
        self.image_dir = image_dir
        self.image_size = image_size
        self.augment = augment

        # Surenkame visus paveikslėlių kelius
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        self.image_paths = [
            os.path.join(image_dir, fname)
            for fname in os.listdir(image_dir)
            if fname.lower().endswith(valid_extensions)
        ]

        if len(self.image_paths) == 0:
            raise ValueError(f"Nerasta paveikslėlių aplanke: {image_dir}")

        print(f"  Rastos {len(self.image_paths)} nuotraukos iš: {image_dir}")

        # Augmentacijos transformacijos (tik mokymo aibei)
        # Augmentacija - dirbtinis duomenų papildymas, kad modelis geriau generalizuotų
        self.augment_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),       # Atsitiktinis apvertimas
            transforms.RandomCrop(image_size, padding=8), # Atsitiktinis apkarpymas
            # transforms.ColorJitter(brightness=0.1),       # Nedidelis ryškumo svyravimas
        ]) if augment else None

        # Bazinė transformacija: pakeičiame dydį į vienodą kvadratą
        self.resize = transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        """
        Grąžina vieną duomenų pavyzdį.

        Returns:
            dict su raktais:
                'L'  : grayscale kanalas [1, H, W], reikšmės [0, 1]
                'ab' : spalvų kanalai [2, H, W], reikšmės [-1, 1]
                'path': nuotraukos kelias (debuginimui)
        """
        img_path = self.image_paths[idx]

        # 1. Įkeliame nuotrauką kaip RGB (3 kanalai)
        try:
            img_rgb = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"  Klaida įkeliant {img_path}: {e}")
            # Grąžiname tuščią jei nepavyko įkelti
            return self.__getitem__((idx + 1) % len(self))

        # 2. Keičiame dydį
        img_rgb = self.resize(img_rgb)

        # 3. Augmentacija (jei įjungta)
        if self.augment and self.augment_transforms:
            img_rgb = self.augment_transforms(img_rgb)

        # 4. PIL → numpy masyvą, reikšmės [0, 255] → [0, 1]
        img_np = np.array(img_rgb, dtype=np.float32) / 255.0

        # 5. RGB → L*a*b* konversija
        # skimage.color.rgb2lab grąžina:
        #   L: [0, 100]
        #   a: [-128, 127]
        #   b: [-128, 127]
        img_lab = rgb2lab(img_np).astype(np.float32)

        # 6. Normalizuojame reikšmes į diapazonu tinkamą neural network
        # L: [0, 100] → [0, 1] (dalijame iš 100)
        # a, b: [-128, 127] → [-1, 1] (dalijame iš 128)
        L_channel  = img_lab[:, :, 0:1] / 100.0              # [H, W, 1]

        # ab_channels = np.clip(img_lab[:, :, 1:3], -128, 127)

        ab_channels = img_lab[:, :, 1:3] / 127.0             # [H, W, 2]

        # 7. Keičiame dimensijų tvarką: [H, W, C] → [C, H, W] (PyTorch formatas)
        L_tensor  = torch.from_numpy(L_channel).permute(2, 0, 1)   # [1, H, W]
        ab_tensor = torch.from_numpy(ab_channels).permute(2, 0, 1) # [2, H, W]

        return {
            'L':    L_tensor,   # Įvestis modeliui
            'ab':   ab_tensor,  # Tikslinė išvestis (ground truth)
            'path': img_path
        }


def create_dataloaders(
    data_dir: str,
    image_size: int = 256,
    batch_size: int = 4,
    val_split: float = 0.2,
    num_workers: int = 2,
    seed: int = 42
) -> tuple[DataLoader, DataLoader]:
    """
    Sukuria mokymo ir validacijos DataLoader objektus.

    Duomenų padalijimas:
    - Visi paveikslėliai randami data_dir aplanke
    - val_split dalis (pvz. 20%) atidedama validacijai
    - Likusieji naudojami mokymui

    Args:
        data_dir: aplankas su visomis nuotraukomis
        image_size: paveikslėlių dydis (kvadratas)
        batch_size: kiek paveikslėlių viename batch
        val_split: validacijos dalis (0.2 = 20%)
        num_workers: lygiagretumo procesai duomenų įkėlimui
        seed: atsitiktinumo seed (atkartojamumui)

    Returns:
        (train_loader, val_loader)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Pilnas dataset (visi paveikslėliai)
    full_dataset = ColorizationDataset(data_dir, image_size, augment=False)
    # train_dataset = ColorizationDataset(data_dir, image_size, augment=True)
    # val_dataset   = ColorizationDataset(data_dir, image_size, augment=False)
    total = len(full_dataset)

    # Apskaičiuojame padalijimo dydžius
    val_size   = int(total * val_split)
    train_size = total - val_size

    print(f"\n  Duomenų padalijimas:")
    print(f"    Viso paveikslėlių : {total}")
    print(f"    Mokymo aibė       : {train_size} ({100*(1-val_split):.0f}%)")
    print(f"    Validacijos aibė  : {val_size} ({100*val_split:.0f}%)")

    # Atsitiktinai dalijame į dvi aibes
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    # Mokymui įjungiame augmentaciją atskirai
    train_dataset.dataset.augment = True

    # Sukuriame DataLoader objektus
    # DataLoader automatiškai sujungia pavyzdžius į batchus
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # Maišome tvarką kiekvieną epochą
        num_workers=num_workers,
        pin_memory=True,       # Greitesnis perkėlimas į GPU
        drop_last=True         # Praleidžiame nepilną paskutinį batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # Validacijai tvarka nesvarbi
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
