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

### api.py

🟦 1. Failo antraštė — ką ji reiškia ir kaip tai paaiškinti
Ši dalis:

Code
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
...
Failas: api.py
Aprašymas: REST API (Flask) modelio iškviečiam per HTTP.
Ką daro:  
Tai dokumentacinė antraštė, paaiškinanti failo paskirtį.

Kodėl reikia:  
Kad bet kuris programuotojas ar dėstytojas iškart suprastų, jog šis failas atsakingas už REST API.

Gynime sakyti:

„api.py yra mano projekto REST API sluoksnis. Jis leidžia modelį iškviesti per HTTP užklausas ir suteikia papildomus balus už vartotojo sąsają.“

🟦 2. Importai — ką jie daro ir kodėl reikalingi
Pagrindiniai importai:
io, base64 — failų ir binarinių duomenų apdorojimas

numpy, torch — skaičiavimai ir modelio inferencija

PIL.Image — vaizdų apdorojimas

rgb2lab, lab2rgb — spalvų konversijos

Flask, request, jsonify — REST API

CORS — leidžia frontendui siųsti užklausas

ColorizationUNet — tavo modelis

lab_to_rgb_image — funkcija iš train.py

Gynime sakyti:

„Importuoju Flask API kūrimui, PyTorch modelio inferencijai, PIL ir skimage vaizdų apdorojimui, o CORS leidžia API naudoti iš naršyklės.“

🟦 3. Flask aplikacijos inicializavimas
python
app = Flask(__name__)
CORS(app)
Ką daro:

Sukuria Flask serverį

Įjungia CORS, kad API būtų pasiekiamas iš kitų domenų (pvz., HTML/JS frontendo)

Kodėl reikia:  
Be CORS naršyklė blokuotų užklausas.

🟦 4. Globalūs kintamieji: modelis ir įrenginys
python
_model = None
_device = None
Ką daro:  
Laiko modelį atmintyje, kad nereikėtų krauti kiekvienai užklausai.

Kodėl reikia:  
Modelio įkėlimas užtrunka 1–3 sekundes.
Lazy loading → serveris startuoja greičiau.

🟦 5. Funkcija get_model() — modelio įkėlimas
Tai viena svarbiausių dalių.

Kas vyksta:
Patikrina, ar modelis jau įkeltas

Jei ne — įkelia checkpoint

Nuskaito base_channels iš config

Sukuria modelį

Įkelia svorius

Perjungia į eval režimą

Grąžina modelį ir device

Kodėl tai svarbu:
Modelis įkeliamas tik vieną kartą

Taupoma atmintis ir laikas

Eval režimas išjungia dropout ir batchnorm mokymą

Gynime sakyti:

„Naudoju lazy loading, kad serveris startuotų greitai, o modelis būtų įkeliamas tik tada, kai pirmą kartą jo prireikia.“

🟦 6. Funkcija preprocess_image() — įvesties paruošimas
Žingsniai:
Bytes → PIL Image

Resize į 256×256

RGB → LAB

Ištraukiamas tik L kanalas

Normalizuojamas į [0,1]

Konvertuojamas į tensor [1, 1, H, W]

Kodėl taip:
Modelis treniruotas LAB erdvėje

Modelis priima tik L kanalą

Normalizacija turi atitikti dataset.py

Gynime sakyti:

„API pusėje atkartojau tą patį preprocessing pipeline, kaip ir treniruotėje, kad modelis gautų identišką įvesties formatą.“

🟦 7. Funkcija tensor_to_pil() — modelio išvesties konversija
Ką daro:
Naudoja tavo lab_to_rgb_image()

Konvertuoja RGB į uint8

Grąžina PIL Image

Kodėl reikia:
JSON negali siųsti numpy masyvų

PIL → PNG → base64 → JSON

🟦 8. Endpoint /health
Ką daro:
Grąžina JSON su:

status

device (cuda/cpu)

ar modelis įkeltas

Kodėl reikia:
Monitoringui

Frontend gali patikrinti, ar API gyvas

🟦 9. Endpoint /colorize — pagrindinis
Tai svarbiausia API dalis.

Žingsniai:
Patikrina, ar failas pateiktas

Perskaito bytes

Įkelia modelį

Paruošia L kanalą

Atlieka inferenciją

Konvertuoja į RGB

Konvertuoja į base64

Grąžina JSON

Kodėl base64?
JSON negali siųsti binarinių duomenų

PNG → bytes → base64 → string

Gynime sakyti:

„Pagrindinis endpoint priima grayscale nuotrauką, atlieka preprocessing, paleidžia modelį ir grąžina nuspalvintą vaizdą base64 formatu.“

🟦 10. Endpoint /colorize_url — alternatyva
Ką daro:
Priima base64 vietoje failo

Naudinga, jei frontend siunčia JSON

🟦 11. Paleidimas
python
if __name__ == '__main__':
    get_model()
    app.run(...)
Kodėl get_model() čia?
Kad pirmoji užklausa nebūtų lėta

Modelis įkeliamas iškart

🟦 12. Kaip paaiškinti API veikimą per gynimą (paruošta kalba)
„api.py faile sukūriau REST API, kuris leidžia modelį iškviesti per HTTP.
Naudoju Flask ir CORS, kad API būtų pasiekiamas iš naršyklės.
Modelis įkeliamas lazy būdu, kad serveris startuotų greitai.
Endpoint /colorize priima grayscale nuotrauką, konvertuoja ją į LAB, ištraukia L kanalą, paleidžia modelį ir grąžina nuspalvintą rezultatą base64 formatu.
Taip pat turiu /health endpoint, kuris leidžia patikrinti API būseną.
Šis API sluoksnis suteikia papildomus balus už vartotojo sąsają ir leidžia modelį naudoti realiame pasaulyje.“
