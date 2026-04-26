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

GMM3 Trečia užduotis – Vaizdų nuspalvinimas (U-Net)

🎨 1. Modelis treniruojamas Lab\ spalvų erdvėje*
Lab* (CIELAB) yra spalvų erdvė, kurią žmogaus akis suvokia natūraliau nei RGB.

Kodėl Lab?
L = šviesumas (grayscale)

a\* = žalia ↔ raudona

b\* = mėlyna ↔ geltona

Kaip tai naudojama tavo projekte?
Į modelį paduodamas tik L kanalas → tai yra juodai balta nuotrauka.

Modelis turi atspėti a\ ir b\** kanalus → t. y. spalvą.

Galiausiai L + a\* + b\* sujungiami į spalvotą vaizdą.

Kodėl tai geriau nei RGB?

RGB kanalai yra stipriai susiję tarpusavyje.

Lab atskiria šviesumą nuo spalvos → modelis mokosi lengviau.

Tai yra standartinis metodas image colorization užduotyse.

🏗️ 2. Architektūra: U‑Net su skip connections
U‑Net yra CNN architektūra, sudaryta iš dviejų dalių:

🔽 Encoder (suspaudimas)
Vaizdas mažinamas (downsampling)

Ištraukiami abstraktūs bruožai

🔼 Decoder (atkūrimas)
Vaizdas didinamas (upsampling)

Rekonstruojama spalvota versija

🔗 Skip connections
Tai jungtys tarp encoder ir decoder sluoksnių.

Ką jos duoda?

Leidžia decoder’iui gauti aukštos raiškos informaciją

Pagerina detalių atkūrimą

Sumažina informacijos praradimą

Tai yra kritiškai svarbu spalvinimo užduotyje, nes reikia išlaikyti:

kontūrus

tekstūras

objektų ribas

⚙️ 3. Mokymas: Adam + ReduceLROnPlateau + gradient clipping
🧮 Adam optimizatorius
Vienas populiariausių optimizatorių, nes:

greitai konverguoja

automatiškai pritaiko mokymosi spartą kiekvienam parametrui

stabilus net su triukšmingais gradientais

📉 ReduceLROnPlateau scheduler
Jei validacijos nuostolis (loss) nustoja gerėti:

mokymosi sparta automatiškai sumažinama

modelis gali išlipti iš „duobių“

pagerina galutinį rezultatą

✂️ Gradient clipping
Apriboja gradientų dydį, kad:

modelis nesprogtų (exploding gradients)

mokymas būtų stabilus

ypač svarbu U‑Net, nes ji gili

📊 4. Apskaičiuojamos metrikos: PSNR, SSIM, MSE
📈 MSE (Mean Squared Error)
Paprasčiausia metrika

Matavimas: kiek vidutiniškai skiriasi pikseliai

Mažesnis = geriau

🔍 SSIM (Structural Similarity Index)
Vertina struktūrą, kontrastą, tekstūrą

Labai svarbu spalvinimo užduotyje

1.0 = identiškas vaizdas

🔊 PSNR (Peak Signal-to-Noise Ratio)
Matavimas, kiek „triukšmingas“ yra rezultatas

Didesnis = geriau

Dažnai naudojama vaizdo kokybės vertinimui
