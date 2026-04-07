# Image Colorization using U-Net | GMM3 Trečia užduotis

**Studento darbas** — Vaizdų nuspalvinimo projektas naudojant U-Net architektūrą PyTorch.

### Aprašymas
- Modelis treniruojamas **L*a*b*** spalvų erdvėje (įvestis: L kanalas / grayscale, išvestis: a* ir b* kanalai)
- Architektūra: **U-Net** su skip connections
- Mokymas: Adam optimizatorius + ReduceLROnPlateau scheduler + gradient clipping
- Apskaičiuojamos metrikos testinėje aibėje: **PSNR**, **SSIM**, **MSE**
- Papildoma funkcija (P2 papildomi balai): REST API (Flask) + paprasta web sąsaja su drag & drop

### Projekto struktūra
├── model.py           # U-Net architektūra
├── dataset.py         # Duomenų įkėlimas ir Lab* konversija
├── train.py           # Mokymo ciklas su metrikomis
├── evaluate.py        # Galutinis vertinimas + vizualizacija
├── api.py             # Flask REST API (P2)
├── index.html         # Vartotojo sąsaja
├── requirements.txt
├── student_info.txt   # Asmeninė informacija (tik atsiskaitymui)
└── checkpoints/       # Išsaugoti modeliai (po treniravimo)
text### Kaip paleisti

```bash
# 1. Įdiegti priklausomybes
pip install -r requirements.txt

# 2. Paruošti duomenis
# Sukurti aplanką ./data/images/ ir įdėti spalvotas nuotraukas (JPG/PNG)

# 3. Treniruoti modelį
python train.py

# 4. Įvertinti rezultatus
python evaluate.py --checkpoint ./checkpoints/best_model.pth --data_dir ./data/images

# 5. Paleisti REST API + web sąsają (P2)
python api.py
# Tada atidaryti index.html naršyklėje
Pastaba:
Asmeninė informacija (vardas, pavardė, LSP numeris) pateikiama faile student_info.txt ir rodoma tik atsiskaitymo metu dėstytojui.
Projektas paruoštas GMM3 trečiai užduočiai (OpenImages V6 variantas).
text### 2. `student_info.txt`  
(Sukurk šį failą ir užpildyk savo duomenimis)

```txt
GMM3 Trečia užduotis – Vaizdų nuspalvinimas (U-Net)

Autorius:          [ĮRAŠYK SAVO VARDĄ IR PAVARDĘ ČIA]
LSP numeris:       [ĮRAŠYK SAVO LSP NUMERĮ ČIA]
Variantas:         OpenImages V6 (gamtos / miesto vaizdai)
Versija:           1.0
Repository:        https://github.com/eimanteras/image-colorization-unet
Data:              2026-04-07

Ši informacija skirta tik atsiskaitymui dėstytojui.
Pastaba: Repository yra private iki atsiskaitymo.
3. Ką pakeisti .py failuose (visuose 5 failuose: model.py, dataset.py, train.py, evaluate.py, api.py)
Viršuje esančią autorių informaciją pakeisk į tokią (rekomenduoju palikti taip):
Python"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Vardas Pavardė]
LSP numeris: [LSP numeris]
Variantas: OpenImages V6 (gamtos / miesto vaizdai)
Versija: 1.0

Failas: model.py
Aprašymas: ...
"""

# Image Colorization using U-Net | GMM3 Trečia užduotis

**Variantas:** OpenImages V6 (gamtos / miesto vaizdai)  
**Versija:** 1.0

Vaizdų nuspalvinimo (Image Colorization) projektas, realizuotas su **U-Net** architektūra PyTorch aplinkoje. Modelis mokomas L*a*b* spalvų erdvėje: įvestis — L kanalas (grayscale), išvestis — a* ir b* kanalai.

## Funkcionalumas

- Duomenų paruošimas ir L*a*b* konversija
- U-Net modelis su skip connections
- Modelio mokymas su metrikų sekimu
- PSNR, SSIM ir MSE metrikos testinėje aibėje
- Vizualūs rezultatai (grayscale → modelio rezultatas → originalas)
- REST API + web sąsaja (papildomi balai **P2**)

## Projekto struktūra
├── model.py          # U-Net architektūra
├── dataset.py        # Duomenų rinkinys ir augmentacija
├── train.py          # Mokymo ciklas
├── evaluate.py       # Vertinimas ir vizualizacija
├── api.py            # Flask REST API (P2)
├── index.html        # Vartotojo sąsaja
├── requirements.txt
└── checkpoints/      # Išsaugoti modeliai


## Kaip paleisti

### 1. Įdiegti priklausomybes
```bash
pip install -r requirements.txt