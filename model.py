"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
LSP numeris: [2016600]
Variantas: OpenImages V6 (gamtos / miesto vaizdai)
Versija: 1.0

Failas: model.py
Aprašymas: U-Net modelio architektūra vaizdų nuspalvinimui.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Pagalbiniai blokai
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """
    Pagrindinis konvoliucinis blokas: Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU

    Kodėl du Conv sluoksniai viename bloke?
    - Pirmas sluoksnis surenka lokalius požymius
    - Antras sluoksnis juos kombinuoja
    - Tai klasikinis VGG / U-Net principas

    Kodėl BatchNorm?
    - Normalizuoja aktyvacijas tarp sluoksnių
    - Stabilizuoja mokymą (leidžia naudoti didesnį learning rate)
    - Veikia kaip regularizacija (mažina overfitting)

    Kodėl ReLU?
    - Nelinijinis aktyvavimas: f(x) = max(0, x)
    - Sprendžia vanishing gradient problemą
    - Greitai skaičiuojamas
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # Pirma Conv → BN → ReLU
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # Antra Conv → BN → ReLU
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """
    Enkoderio blokas: ConvBlock → MaxPool (sumažina erdvinę rezoliuciją 2x)

    MaxPool2d(2) padalija aukštį ir plotį iš 2:
    - Sumažina parametrų skaičių
    - Padidina receptive field (modelis „mato" didesnę sritį)
    - Išsaugo svarbiausius požymius
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            conv_out : požymių žemėlapiai PRIEŠ pooling (naudojami skip connection)
            pooled   : požymių žemėlapiai PO pooling (perduodami toliau)
        """
        conv_out = self.conv(x)
        pooled   = self.pool(conv_out)
        return conv_out, pooled


class DecoderBlock(nn.Module):
    """
    Dekoderio blokas: Upsample → sujungti su skip connection → ConvBlock

    Kaip veikia:
    1. ConvTranspose2d (arba Upsample) padidina erdvinę rezoliuciją 2x
    2. Sujungiame su atitinkamo enkoderio lygio požymiais (skip connection)
    3. ConvBlock apdoroja sujungtus požymius

    Skip connections - pagrindinis U-Net pranašumas:
    - Sujungia enkoderio ir dekoderio požymius tame pačiame lygyje
    - Išsaugo detalią erdvinę informaciją (kontūrai, tekstūros)
    - Be jų dekoderis prarastų tikslias pozicijas
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # ConvTranspose2d dvigubina erdvinę rezoliuciją (atvirkščias Conv)
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=2, stride=2
        )
        # Po sujungimo su skip connection kanalų skaičius padvigubėja
        self.conv = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x    : požymiai iš gilesnio lygio
            skip : požymiai iš enkoderio (skip connection)
        """
        x = self.upsample(x)

        # Jei dydžiai nesutampa dėl apvalinimo (nelyginis skaičius),
        # apkerpame skip connection iki x dydžio
        if x.shape != skip.shape:
            skip = skip[:, :, :x.shape[2], :x.shape[3]]

        # Sujungiame palei kanalų dimensiją (dim=1)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Pagrindinis U-Net modelis
# ---------------------------------------------------------------------------

class ColorizationUNet(nn.Module):
    """
    U-Net architektūra vaizdų nuspalvinimui.

    Architektūros schema:
                    [Bottleneck]
                   /             \\
        [Enc3] ←skip→           [Dec3]
          |                        |
        [Enc2] ←skip→           [Dec2]
          |                        |
        [Enc1] ←skip→           [Dec1]
          |                        |
        [Input: 1 kanalas]     [Output: 2 kanalai]
             L (grayscale)          a*, b* (spalvos)

    Kanalų skaičiai:
    - Enkoderis: 1 → 64 → 128 → 256 → 512
    - Bottleneck: 512 → 1024
    - Dekoderis: 1024 → 512 → 256 → 128 → 64
    - Išvestis: 64 → 2

    Įvestis:  [B, 1, H, W]   - L kanalas (grayscale)
    Išvestis: [B, 2, H, W]   - a*, b* kanalai (spalvos)
    """

    def __init__(self, base_channels: int = 64):
        """
        Args:
            base_channels: pradinis kanalų skaičius (kiekvienas lygis dvigubina)
        """
        super().__init__()

        c = base_channels  # 64

        # --- Enkoderis (mažina rezoliuciją, didina kanalų skaičių) ---
        self.enc1 = EncoderBlock(1,     c)       # 1   → 64,  rezoliucija /2
        self.enc2 = EncoderBlock(c,     c*2)     # 64  → 128, rezoliucija /4
        self.enc3 = EncoderBlock(c*2,   c*4)     # 128 → 256, rezoliucija /8
        self.enc4 = EncoderBlock(c*4,   c*8)     # 256 → 512, rezoliucija /16

        # --- Bottleneck (giliausias lygis, mažiausia rezoliucija) ---
        # Čia modelis turi "suprasti" bendrą vaizdą
        self.bottleneck = ConvBlock(c*8, c*16)   # 512 → 1024

        # --- Dekoderis (didina rezoliuciją, naudoja skip connections) ---
        self.dec4 = DecoderBlock(c*16, c*8)      # 1024 → 512
        self.dec3 = DecoderBlock(c*8,  c*4)      # 512  → 256
        self.dec2 = DecoderBlock(c*4,  c*2)      # 256  → 128
        self.dec1 = DecoderBlock(c*2,  c)        # 128  → 64

        # --- Išvesties sluoksnis ---
        # 1x1 Conv: sumažina kanalų skaičių nuo 64 iki 2 (a*, b*)
        self.output_conv = nn.Sequential(
            nn.Conv2d(c, 2, kernel_size=1),
            nn.Tanh()  # Tanh → išvestis [-1, 1], atitinka normalizuotus a*, b*
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Priekinė eiga (forward pass).

        Args:
            x: L kanalas [B, 1, H, W], reikšmės [0, 1]

        Returns:
            ab: a*, b* kanalai [B, 2, H, W], reikšmės [-1, 1]
        """
        # --- Enkoderis ---
        # Kiekvienas EncoderBlock grąžina (skip, toliau)
        skip1, x = self.enc1(x)   # skip1: [B, 64,  H,   W  ], x: [B, 64,  H/2, W/2]
        skip2, x = self.enc2(x)   # skip2: [B, 128, H/2, W/2], x: [B, 128, H/4, W/4]
        skip3, x = self.enc3(x)   # skip3: [B, 256, H/4, W/4], x: [B, 256, H/8, W/8]
        skip4, x = self.enc4(x)   # skip4: [B, 512, H/8, W/8], x: [B, 512, H/16,W/16]

        # --- Bottleneck ---
        x = self.bottleneck(x)    # [B, 1024, H/16, W/16]

        # --- Dekoderis (su skip connections) ---
        x = self.dec4(x, skip4)   # [B, 512, H/8, W/8]
        x = self.dec3(x, skip3)   # [B, 256, H/4, W/4]
        x = self.dec2(x, skip2)   # [B, 128, H/2, W/2]
        x = self.dec1(x, skip1)   # [B, 64,  H,   W  ]

        # --- Išvestis ---
        ab = self.output_conv(x)  # [B, 2, H, W]
        return ab

    def count_parameters(self) -> int:
        """Suskaičiuoja treniruojamų parametrų kiekį."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Testavimas (paleidžiamas tiesiogiai)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("Testuojamas modelis...\n")

    model = ColorizationUNet(base_channels=64)
    model.eval()

    # Imituojame vieną batch: 2 nuotraukos, 1 kanalas, 256x256
    dummy_input = torch.randn(2, 1, 256, 256)

    with torch.no_grad():
        output = model(dummy_input)

    print(f"  Įvesties forma  : {dummy_input.shape}")
    print(f"  Išvesties forma : {output.shape}")
    print(f"  Išvesties min   : {output.min():.4f}")
    print(f"  Išvesties max   : {output.max():.4f}")
    print(f"  Parametrų sk.  : {model.count_parameters():,}")
    print("\nModelis veikia teisingai!")
