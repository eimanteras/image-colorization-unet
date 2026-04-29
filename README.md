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

### dataset.py

🟦 1. Failo antraštė — ką ji reiškia
Ši dalis:

Code
Failas: dataset.py
Aprašymas: Duomenų įkėlimas ir paruošimas mokymui.
Ką daro:  
Tai dokumentacinė antraštė, paaiškinanti failo paskirtį.

Gynime sakyti:

„dataset.py atsakingas už visą duomenų paruošimą: RGB → LAB konversiją, normalizaciją, augmentaciją ir tensorių formavimą.“

🟦 2. Importai — kodėl jų reikia
Pagrindiniai importai:
os — failų sistemos operacijos

numpy — skaičiavimai

PIL.Image — vaizdų įkėlimas

rgb2lab — konversija į LAB

torch — tensoriai

Dataset, DataLoader — PyTorch duomenų API

transforms — augmentacija ir resize

Gynime sakyti:

„Naudoju PIL ir skimage vaizdų apdorojimui, PyTorch Dataset/DataLoader duomenų tiekimui, o torchvision transforms — augmentacijai.“

🟦 3. Klasė ColorizationDataset — pagrindinis dataset objektas
Tai yra PyTorch Dataset, kuris:

įkelia RGB vaizdą,

konvertuoja į LAB,

normalizuoja,

grąžina tensorius L ir ab kanalams.

🟦 4. __init__ — dataset inicializavimas
Ką daro:
Išsaugo parametrus (image_dir, image_size, augment)

Surenka visus paveikslėlių kelius

Patikrina, ar aplanke yra nuotraukų

Paruošia augmentacijos transformacijas

Paruošia resize transformaciją

Kodėl taip:
Dataset turi žinoti, kur yra nuotraukos

Augmentacija naudojama tik mokymui

Resize užtikrina vienodą įvesties dydį

Gynime sakyti:
„Dataset konstruktorius surenka visus paveikslėlius, paruošia augmentaciją ir resize transformacijas. Tai leidžia vienodai apdoroti visus duomenis.“

🟦 5. __len__ — dataset dydis
python
def __len__(self):
    return len(self.image_paths)
Ką daro:  
Grąžina, kiek turime nuotraukų.

Kodėl reikia:  
DataLoader turi žinoti dataset ilgį.

🟦 6. __getitem__ — svarbiausia dataset dalis
Tai yra širdis — čia vyksta visas duomenų paruošimas.

Žingsnis po žingsnio:
1. Įkeliame RGB vaizdą
python
img_rgb = Image.open(img_path).convert('RGB')
PIL atidaro vaizdą

.convert('RGB') užtikrina 3 kanalus

Kodėl reikia:  
Kai kurie vaizdai gali būti PNG su alfa kanalu.

2. Keičiame dydį
python
img_rgb = self.resize(img_rgb)
Resize į 256×256 (ar kitą nurodytą dydį)

Kodėl reikia:  
Modelis priima tik fiksuoto dydžio įvestį.

3. Augmentacija (tik mokymui)
python
if self.augment:
    img_rgb = self.augment_transforms(img_rgb)
Augmentacijos:

horizontal flip

random crop

Kodėl reikia:  
Pagerina generalizaciją, sumažina overfitting.

4. PIL → numpy
python
img_np = np.array(img_rgb, dtype=np.float32) / 255.0
Konvertuoja į numpy

Normalizuoja į [0,1]

5. RGB → LAB
python
img_lab = rgb2lab(img_np).astype(np.float32)
LAB reikšmės:

L ∈ [0, 100]

a ∈ [-128, 127]

b ∈ [-128, 127]

Kodėl LAB?

L atskirtas nuo spalvos

Modelis prognozuoja tik 2 kanalus (a/b)

Lengvesnė regresijos užduotis

6. Normalizacija
L kanalas:
python
L_channel = img_lab[:, :, 0:1] / 100.0
→ L ∈ [0,1]

ab kanalai:
python
ab_channels = img_lab[:, :, 1:3] / 127.0
→ ab ∈ [-1,1]

Kodėl taip:  
Neuroniniai tinklai geriausiai mokosi, kai įvestys yra normalizuotos.

7. Permutacija į PyTorch formatą
python
L_tensor = torch.from_numpy(L_channel).permute(2,0,1)
ab_tensor = torch.from_numpy(ab_channels).permute(2,0,1)
Keičia:

iš [H, W, C]

į [C, H, W]

Kodėl reikia:  
PyTorch CNN sluoksniai priima [batch, channels, height, width].

8. Grąžinamas dict
python
return {
    'L': L_tensor,
    'ab': ab_tensor,
    'path': img_path
}
Kodėl dict?  
Aiškiau ir patogiau nei tuple.

🟦 7. Funkcija create_dataloaders — padalina duomenis ir sukuria DataLoader
Žingsniai:
Nustato seed (atkartojamumui)

Sukuria pilną dataset

Padalina į train/val

Įjungia augmentaciją tik train daliai

Sukuria DataLoader objektus

Kodėl random_split?
python
train_dataset, val_dataset = torch.utils.data.random_split(...)
Atsitiktinai padalina dataset

Užtikrina, kad train ir val būtų iš tos pačios distribucijos

Kodėl pin_memory=True?
Greitesnis perkėlimas į GPU

Ypač svarbu su mažais batch size

Kodėl drop_last=True treniravime?
CNN modeliai geriau mokosi su pilnais batch’ais

Stabilizuoja batchnorm statistiką

🟦 8. Kaip paaiškinti dataset.py per gynimą (paruošta kalba)
„dataset.py faile įgyvendinau visą duomenų paruošimo pipeline.
Kiekviena RGB nuotrauka konvertuojama į LAB spalvų erdvę, iš kurios L kanalas naudojamas kaip modelio įvestis, o a/b kanalai — kaip tikslinė išvestis.
L normalizuoju į [0,1], o a/b į [-1,1], kad tinklas mokytųsi stabiliai.
Taip pat įgyvendinau duomenų augmentaciją, kuri taikoma tik mokymo rinkiniui.
create_dataloaders funkcija padalina duomenis į mokymo ir validacijos aibes ir sukuria DataLoader objektus.
Tai užtikrina efektyvų, nuoseklų ir atkartojamą duomenų tiekimą modelio treniravimui.“

### evaluate.py

🟦 1. Failo antraštė — ką ji reiškia
Ši dalis:

Code
Failas: evaluate.py
Aprašymas: Išsaugoto modelio įvertinimas ant testinės aibės.
           Apskaičiuoja PSNR, SSIM, MSE ir išsaugo vizualinius rezultatus.
Ką daro:  
Tai dokumentacinė antraštė, paaiškinanti failo paskirtį.

Gynime sakyti:

„evaluate.py atsakingas už galutinį modelio įvertinimą: metrikų skaičiavimą, vizualizacijų generavimą ir ataskaitos paruošimą.“

🟦 2. Importai — kodėl jų reikia
Pagrindiniai importai:
argparse — komandinių parametrų nuskaitymas

numpy, torch — skaičiavimai ir inferencija

matplotlib — grafikai

PIL.Image — vaizdų apdorojimas

rgb2lab, lab2rgb — spalvų konversijos

compare_psnr, compare_ssim — metrikos

tqdm — progreso juosta

ColorizationUNet — modelio architektūra

create_dataloaders — duomenų įkėlimas

lab_to_rgb_image, compute_metrics — funkcijos iš train.py

Gynime sakyti:

„Importuoju visus įrankius, reikalingus modelio įkėlimui, inferencijai, metrikų skaičiavimui ir vizualizacijoms.“

🟦 3. Funkcija evaluate_model() — pagrindinis vertinimo pipeline
Tai pagrindinė funkcija, kuri:

Įkelia modelį iš checkpoint

Įkelia testinius duomenis

Atlieka inferenciją

Skaičiuoja MSE, PSNR, SSIM

Išsaugo vizualinius rezultatus

Išsaugo metrikų diagramą

Išsaugo tekstinę ataskaitą

🟩 3.1. Rezultatų aplanko sukūrimas
python
os.makedirs(results_dir, exist_ok=True)
Kodėl reikia:  
Kad būtų kur išsaugoti grafikus ir vizualizacijas.

🟩 3.2. Įrenginio parinkimas
python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
Kodėl reikia:  
Inferencija GPU yra 10–50 kartų greitesnė.

🟩 3.3. Modelio įkėlimas iš checkpoint
python
checkpoint = torch.load(checkpoint_path, map_location=device)
Įkelia svorius

Nuskaito config

Nuskaito epochą

Nuskaito validacijos loss

python
model = ColorizationUNet(base_channels=base_channels).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
Kodėl eval():  
Išjungia dropout ir batchnorm mokymą.

🟩 3.4. Duomenų įkėlimas
python
_, val_loader = create_dataloaders(...)
Kodėl tik val_loader?  
Vertinimui naudojama tik testinė/validacijos aibė.

🟩 3.5. Metrikų skaičiavimas
python
metrics = compute_metrics(pred_ab.cpu(), ab_batch.cpu(), L_batch.cpu())
compute_metrics daro:

Konvertuoja į RGB

Skaičiuoja:

MSE

PSNR

SSIM

Kodėl RGB?  
Tai atspindi realią vizualinę kokybę.

🟩 3.6. Vizualizacijų surinkimas
python
if batch_idx < 2:
    visual_batches.append(...)
Kodėl tik pirmi 2 batch’ai?  
Kad nereikėtų saugoti šimtų vaizdų.

🟩 3.7. Galutinės metrikos
python
final_metrics = {
    'MSE': np.mean(all_mse),
    'PSNR': np.mean(all_psnr),
    'SSIM': np.mean(all_ssim),
    ...
}
Papildomai:  
Skaičiuojamas PSNR ir SSIM standartinis nuokrypis.

🟩 3.8. Kokybės interpretacija
python
if psnr_val >= 35: quality = "Puikus"
elif psnr_val >= 28: quality = "Geras"
...
Kodėl:  
Kad dėstytojas iškart matytų kokybės lygį.

🟩 3.9. Vizualinių rezultatų išsaugojimas
python
save_visual_comparison(...)
Išsaugomas paveikslas su:

grayscale

modelio rezultatu

originalu

metrikomis

🟩 3.10. Metrikų diagrama
python
save_metrics_chart(final_metrics, results_dir)
Išsaugomas bar chart su:

MSE

PSNR

SSIM

🟩 3.11. Tekstinė ataskaita
python
save_text_report(...)
Išsaugomas .txt failas su:

checkpoint informacija

metrikomis

metrikų paaiškinimu

🟦 4. Funkcija save_visual_comparison() — vizualizacijų generavimas
Ką daro:
Surenka kelis pavyzdžius

Konvertuoja į RGB

Skaičiuoja PSNR/SSIM/MSE kiekvienam pavyzdžiui

Sudeda į 3 stulpelių paveikslą

Išsaugo kaip PNG

Kodėl svarbu:
Tai privaloma pagal užduotį

Leidžia vizualiai įvertinti modelio kokybę

Parodo, kur modelis klysta

🟦 5. Funkcija save_metrics_chart() — metrikų diagrama
Ką daro:
Nubraižo 3 bar chart’us

Prideda error bars (PSNR_std, SSIM_std)

Išsaugo kaip PNG

Kodėl svarbu:
Vizualiai parodo modelio stabilumą

Parodo rezultatų variaciją

🟦 6. Funkcija save_text_report() — tekstinė ataskaita
Ką daro:
Sukuria .txt failą

Įrašo:

epochą

val_loss

MSE

PSNR

SSIM

paaiškinimus

Kodėl svarbu:
Tai gali būti pridėta prie atsiskaitymo

Leidžia dėstytojui greitai įvertinti modelį

🟦 7. Funkcija colorize_single_image() — atsiskaitymo metu
Ką daro:
Įkelia vieną grayscale nuotrauką

Paruošia L kanalą

Atlieka inferenciją

Grąžina RGB rezultatą

(pasirinktinai) išsaugo PNG

Kodėl svarbu:
Dėstytojas gali duoti naują nuotrauką

Tu gali ją nuspalvinti vietoje

🟦 8. Paleidimas per komandų eilutę
bash
python evaluate.py --checkpoint ./checkpoints/best_model.pth --data_dir ./data/images
Kodėl argparse?  
Kad būtų galima keisti parametrus be kodo redagavimo.

🟦 9. Kaip paaiškinti evaluate.py per gynimą (paruošta kalba)
„evaluate.py faile įgyvendinau pilną modelio įvertinimo pipeline.
Pirmiausia įkeliu modelį iš checkpoint, tada įkeliu testinius duomenis ir atlieku inferenciją.
Kiekvienam batch’ui skaičiuoju MSE, PSNR ir SSIM metrikas RGB erdvėje, nes tai geriausiai atspindi vizualinę kokybę.
Taip pat sugeneruoju vizualinius palyginimus: grayscale → modelio rezultatas → originalas.
Galiausiai išsaugau metrikų diagramą ir tekstinę ataskaitą.
Šis failas leidžia objektyviai įvertinti modelio kokybę ir pateikti aiškius, interpretuojamus rezultatus.“

### model.py

🟦 1. Failo antraštė — ką ji reiškia
Ši dalis:

Code
Failas: model.py
Aprašymas: U-Net modelio architektūra vaizdų nuspalvinimui.
Ką daro:  
Tai dokumentacinė antraštė, paaiškinanti, kad šiame faile aprašyta visa U‑Net architektūra, naudojama spalvinimui.

Gynime sakyti:

„model.py faile įgyvendinau U‑Net architektūrą, kuri priima L kanalą ir prognozuoja a/b spalvų kanalus.“

🟦 2. Importai
python
import torch
import torch.nn as nn
Ką daro:  
Importuoja PyTorch ir neuroninių tinklų modulius.

Kodėl reikia:  
Visi sluoksniai (Conv2d, BatchNorm, ReLU, ConvTranspose2d) yra nn.Module.

🟦 3. ConvBlock — pagrindinis konvoliucinis blokas
Kodėl jis egzistuoja?
Tai klasikinis U‑Net/VGG stiliaus blokas:

Conv → BN → ReLU

Conv → BN → ReLU

Kodėl du Conv sluoksniai?
Pirmas išgauna lokalius požymius

Antras juos apjungia ir išplečia reprezentaciją

Tai padidina modelio išraiškingumą be per didelio parametrų skaičiaus

Kodėl BatchNorm?
Stabilizuoja gradientus

Leidžia naudoti didesnį learning rate

Veikia kaip regularizacija

Kodėl ReLU?
Greitas

Neprisotintas

Sprendžia vanishing gradient problemą

✔ ConvBlock konstrukcija
python
self.block = nn.Sequential(
    nn.Conv2d(...),
    nn.BatchNorm2d(...),
    nn.ReLU(inplace=True),
    nn.Conv2d(...),
    nn.BatchNorm2d(...),
    nn.ReLU(inplace=True),
)
Formos:
Jei įėjimas [B, C, H, W], išėjimas:

[B, out_channels, H, W]

🟦 4. EncoderBlock — enkoderio blokas
Sudėtis:
ConvBlock

MaxPool2d(2) — sumažina rezoliuciją per pusę

Kodėl MaxPool?
Sumažina skaičiavimų kiekį

Padidina receptive field

Leidžia modeliui matyti didesnį kontekstą

Ką grąžina?
python
return conv_out, pooled
conv_out — naudojamas skip connection

pooled — keliauja į gilesnį sluoksnį

🟦 5. DecoderBlock — dekoderio blokas
Sudėtis:
ConvTranspose2d — padidina rezoliuciją 2×

Sujungimas su skip connection

ConvBlock — apdoroja sujungtus požymius

Kodėl skip connections?
U‑Net esmė

Leidžia dekoderiui atgauti tikslią erdvinę informaciją

Be jų spalvinimas būtų neryškus ir netikslus

Kodėl ConvTranspose2d?
Tai „atvirkštinis“ konvoliucinis sluoksnis

Atkuria rezoliuciją be interpolacijos

🟦 6. ColorizationUNet — pagrindinis modelis
Tai pilna U‑Net architektūra.

✔ 6.1. Kanalų schema
Enkoderis:
Lygis	Įėjimas	Išėjimas	Rezoliucija
enc1	1	64	H/2
enc2	64	128	H/4
enc3	128	256	H/8
enc4	256	512	H/16


Bottleneck:
512 → 1024

Dekoderis:
Lygis	Įėjimas	Išėjimas	Rezoliucija
dec4	1024	512	H/8
dec3	512	256	H/4
dec2	256	128	H/2
dec1	128	64	H


Išvestis:
64 → 2 (a, b)

✔ 6.2. Išvesties aktyvacija — Tanh
python
nn.Tanh()
Kodėl Tanh?
Tanh ∈ [-1, 1]

Tai tiksliai atitinka normalizuotus a/b kanalus

Kodėl ne Sigmoid?
Sigmoid ∈ [0,1] — netinka LAB spalvų erdvei

🟦 7. Forward pass — kaip duomenys keliauja per modelį
1. Enkoderis
python
skip1, x = self.enc1(x)
skip2, x = self.enc2(x)
skip3, x = self.enc3(x)
skip4, x = self.enc4(x)
Kiekviename lygyje:

skip saugo aukštos raiškos požymius

x keliauja gilyn

2. Bottleneck
python
x = self.bottleneck(x)
Čia modelis „supranta“ globalų vaizdo kontekstą.

3. Dekoderis
python
x = self.dec4(x, skip4)
x = self.dec3(x, skip3)
x = self.dec2(x, skip2)
x = self.dec1(x, skip1)
Kiekviename lygyje:

Rezoliucija padvigubinama

Sujungiama su skip connection

Apdorojama ConvBlock

4. Išvestis
python
ab = self.output_conv(x)
Grąžina:

[B, 2, H, W]

reikšmės ∈ [-1, 1]

🟦 8. count_parameters()
python
return sum(p.numel() for p in self.parameters() if p.requires_grad)
Ką daro:  
Suskaičiuoja treniruojamų parametrų skaičių.

Kodėl svarbu:  
Gali parodyti modelio sudėtingumą.

🟦 9. Testavimo blokas
Kai paleidi model.py tiesiogiai:

Sukuria modelį

Sukuria atsitiktinį įvesties batch

Paleidžia forward

Patikrina formas ir reikšmes

Kodėl reikia:  
Tai greitas sanity check.

🟦 10. Kaip paaiškinti model.py per gynimą (paruošta kalba)
„model.py faile įgyvendinau U‑Net architektūrą, kuri puikiai tinka vaizdų rekonstrukcijai.
Enkoderis palaipsniui mažina rezoliuciją ir didina kanalų skaičių, išgaudamas vis sudėtingesnius požymius.
Bottleneck sluoksnyje modelis mato visą vaizdo kontekstą.
Dekoderis palaipsniui atkuria rezoliuciją ir naudoja skip connections, kad išlaikytų tikslią erdvinę informaciją.
Išvesties sluoksnis su Tanh aktyvacija grąžina normalizuotus a/b kanalus intervale [-1,1].
Tai leidžia modelį tiesiogiai naudoti LAB spalvų erdvėje, kur L yra įvestis, o a/b — prognozuojami spalvų kanalai.“

### train.py

🟦 1. Importai — kodėl jų reikia
python
import os, time, numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from skimage.metrics import ...
from skimage.color import lab2rgb
import matplotlib.pyplot as plt
from tqdm import tqdm
Ką daro:
os, time — failų sistema, laiko matavimas

numpy — skaičiavimai

torch — tensoriai, GPU, modeliai

optim — optimizatoriai

DataLoader — batch’ų generavimas

skimage — PSNR/SSIM ir LAB→RGB

matplotlib — vizualizacijos

tqdm — progreso juosta

Kodėl reikia:
Visi šie moduliai naudojami treniravimui, metrikoms, vizualizacijoms.

🟦 2. Funkcija lab_to_rgb_image() — konversija iš LAB į RGB
Ką daro:
Priima normalizuotus L ir ab tensorius

Denormalizuoja:

L: [0,1] → [0,100]

ab: [-1,1] → [-128,127]

Sujungia į LAB formatą

Konvertuoja į RGB su lab2rgb

Apriboja RGB į [0,1]

Kodėl reikia:
Modelis dirba LAB erdvėje, bet žmogus mato RGB.
Ši funkcija būtina vizualizacijoms ir metrikoms.

Galimos klaidos:
lab2rgb gali išmesti perspėjimus dėl gamuto ribų.

Gynime sakyti:
„Kadangi modelis prognozuoja spalvą LAB erdvėje, turiu konvertuoti į RGB vizualizacijai. Funkcija denormalizuoja kanalus ir naudoja skimage.lab2rgb.“

🟦 3. Funkcija compute_metrics() — MSE, PSNR, SSIM
Ką daro:
Konvertuoja prognozuotą ir tikrą vaizdą į RGB

Skaičiuoja:

MSE — pikselių lygio klaida

PSNR — signalo ir triukšmo santykis

SSIM — struktūrinis panašumas

Kodėl RGB?
Metrikos turi būti skaičiuojamos galutinėje erdvėje, kurią mato žmogus.

Gynime sakyti:
„Metrikas skaičiuoju RGB erdvėje, nes tai atspindi realią vizualinę kokybę.“

🟦 4. Funkcija train_one_epoch() — mokymo ciklas
Tai pagrindinis PyTorch treniravimo algoritmas.

Žingsniai:
1. model.train()
Įjungia dropout ir batchnorm mokymo režimą.

2. optimizer.zero_grad()
Išvalo gradientus (PyTorch juos kaupia).

3. pred_ab = model(L_batch)
Forward pass — modelis prognozuoja a/b kanalus.

4. loss = criterion(pred_ab, ab_batch)
L1 loss tarp prognozuotų ir tikrų ab.

5. loss.backward()
Backpropagation — apskaičiuoja gradientus.

6. clip_grad_norm_
Apsaugo nuo gradientų sprogimo.

7. optimizer.step()
Atnaujina modelio svorius.

Gynime sakyti:
„Tai standartinis PyTorch treniravimo ciklas su gradientų karpymu stabilumui.“

🟦 5. Funkcija validate() — validacijos ciklas
Ką daro:
model.eval() — išjungia dropout

@torch.no_grad() — išjungia gradientus

Skaičiuoja:

validacijos loss

MSE

PSNR

SSIM

Kodėl reikia:
Validacija parodo, ar modelis generalizuoja.

Gynime sakyti:
„Validacijoje neskaičiuoju gradientų, todėl procesas greitesnis ir stabilesnis.“

🟦 6. Funkcija save_sample_results() — vizualizacijos
Ką daro:
Paimamas vienas batch

Išsaugomas palyginimas:

Grayscale L

Modelio RGB

Tikras RGB

Kodėl reikia:
Tai privaloma pagal užduotį ir būtina gynybai.

🟦 7. Funkcija train() — visas mokymo pipeline
Tai svarbiausia failo dalis.

Žingsniai:
1. Parenkamas įrenginys (CPU/GPU)
2. Įkeliami duomenys
python
train_loader, val_loader = create_dataloaders(...)
3. Inicializuojamas modelis
python
model = ColorizationUNet(...)
4. Nuostolių funkcija
python
criterion = nn.L1Loss()
5. Optimizatorius
python
optimizer = optim.Adam(...)
6. LR scheduler
python
ReduceLROnPlateau
Mažina learning rate, jei val_loss negerėja.

7. Early stopping
Stabdo mokymą, jei 5 epochas nėra pagerėjimo.

8. Modelio išsaugojimas
Išsaugo tik geriausią modelį.

9. Vizualizacijos
Kas kelias epochas išsaugomi pavyzdžiai.

10. Grafikai
Nubraižomi:

train loss

val loss

PSNR

SSIM

MSE

Gynime sakyti:
„Mokymo ciklas turi LR scheduler, early stopping ir automatinį geriausio modelio išsaugojimą. Tai užtikrina stabilų ir efektyvų mokymą.“

🟦 8. Funkcija plot_training_history() — mokymo grafikai
Ką daro:
Nubraižo 4 grafikus:

Train vs Val loss

PSNR

SSIM

MSE

Kodėl reikia:
Vizualiai parodo modelio progresą.

🟦 9. Paleidimas su CONFIG
python
if __name__ == '__main__':
    CONFIG = {...}
    train(CONFIG)
Kodėl taip:
Parametrai atskirti nuo kodo

Lengva keisti be perrašymo

🟦 10. Kaip paaiškinti train.py per gynimą (paruošta kalba)
„train.py faile įgyvendinau visą mokymo pipeline.
Pirmiausia įkeliu duomenis, inicializuoju U‑Net modelį, optimizatorių ir L1 nuostolių funkciją.
Kiekvienoje epochoje vyksta treniravimo ir validacijos ciklai, kuriuose skaičiuoju MSE, PSNR ir SSIM metrikas.
Naudoju ReduceLROnPlateau scheduler ir early stopping, kad mokymas būtų stabilus.
Taip pat kas kelias epochas išsaugau vizualinius rezultatus ir galiausiai nubraižau mokymo istorijos grafikus.
Tai leidžia objektyviai įvertinti modelio progresą ir užtikrina geriausio modelio išsaugojimą.“
