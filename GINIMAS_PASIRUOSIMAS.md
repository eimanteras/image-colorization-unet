Projekto apžvalga
Trumpai:  
Vaizdų spalvinimas naudojant U‑Net architektūrą, kuri iš L kanalo (LAB spalvų erdvėje) prognozuoja a/b kanalus. Modelis treniruojamas su vaizdais iš data/images ir vertinamas naudojant PSNR / SSIM / MSE metrikas.

Failai (greita struktūra)
train.py – treniravimo ciklas, validacija, vizualizacija, metrikų skaičiavimas.

dataset.py – duomenų rinkinio klasė ir DataLoader kūrimas (RGB → LAB, normalizacija).

model.py – ColorizationUNet modelio architektūra (encoder–decoder su skip jungtimis).

evaluate.py – skriptai modelių vertinimui testų rinkinyje.

api.py – paprastas inferencijos / web UI backend’as (jei naudojamas).

Kaip paaiškinti bet kurią kodo eilutę (strategija)
Ką ji daro: įvardyti operacijos tipą (priskyrimas, funkcijos kvietimas, importas, ciklas, sąlyga).

Kodėl to reikia: susieti su algoritmu (duomenų apdorojimas, stabilumas, našumas, UX).

Tipai ir reikšmių ribos: paminėti laukiamus tipus ir intervalus (pvz., L ∈ [0,1], a/b ∈ [-1,1]).

Šalutiniai efektai: GPU perkėlimai, in‑place operacijos, būsenos keitimai (optimizer.step, scheduler.step).

Galimos problemos: skaitmeninis stabilumas, dtype neatitikimai, formų neatitikimai, gamut clipping (lab2rgb perspėjimai).

Pagrindinės funkcijos — ką paminėti trumpai
lab_to_rgb_image(L_norm, ab_norm) (train.py)
Konvertuoja normalizuotus L ir ab kanalus į RGB vizualizacijai.

Žingsniai:

denormalizuoja (L → 100, ab → 127),

apriboja reikšmes į galiojančius LAB intervalus,

sujungia kanalus,

kviečia skimage.color.lab2rgb,

apriboja RGB į [0,1].

Pastaba:  
lab2rgb gali apkarpyti spalvas, kurios patenka už sRGB gamuto ribų — tai normalu; įvestys apkarpomos, kad sumažinti perspėjimus.

compute_metrics(pred_ab, true_ab, L) (train.py)
Sukuria RGB vaizdus iš prognozuotų ir tikrųjų ab kanalų, apskaičiuoja MSE, PSNR, SSIM kiekvienam pavyzdžiui ir vidurkius.

Paaiškinti:

data_range=1.0,

channel_axis naudojamas SSIM skaičiavimui.

train_one_epoch(...) (train.py)
Standartinis PyTorch treniravimo ciklas:

model.train()

zero_grad

forward

loss

backward

gradient clipping

optimizer.step

Pastaba: gradientų karpymas apsaugo nuo gradientų sprogimo.

validate(...) (train.py)
model.eval()

@torch.no_grad()

skaičiuoja nuostolį ir metrikas nekeičiant svorių.

save_sample_results(...) (train.py)
paima vieną batch’ą,

sukuria palyginimo tinklelį (grayscale / predicted / original),

išsaugo PNG.

ColorizationDataset.getitem (dataset.py)
įkelia vaizdą,

pakeičia dydį,

taiko augmentaciją (jei reikia),

konvertuoja į LAB,

normalizuoja:

L → [0,1],

ab → [-1,1],

grąžina tensorius:

L formos [1, H, W],

ab formos [2, H, W].

Pastaba: naudojamas 127.0 daliklis (ir clipping).
Priežastis: simetriškas skalavimas neuroniniam regresavimui.

create_dataloaders(...) (dataset.py)
padalina dataset’ą į train/val su fiksuota seed,

įjungia augmentaciją tik treniravimo rinkiniui,

grąžina PyTorch DataLoader objektus.

Modelis (ColorizationUNet) (model.py)
Paaiškinti:

encoder / decoder etapai,

skip jungtys,

paskutinis konvoliucinis sluoksnis grąžina 2 kanalus (ab).

Paminėti išėjimo aktyvaciją (tanh/sigmoid, priklausomai nuo normalizacijos).

Svarbios eilutės, kurias verta mokėti paaiškinti
ab = np.clip(ab_norm * 127.0, -128.0, 127.0)  
→ denormalizuoja a/b; clipping apsaugo nuo neteisingų LAB reikšmių.

torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  
→ stabilizuoja treniravimą.

scheduler.step(val_metrics['loss'])  
→ ReduceLROnPlateau naudoja validacijos nuostolį LR mažinimui.

@torch.no_grad() ir model.eval() validacijoje
→ išjungia gradientus ir nustato BatchNorm/Dropout į eval režimą.

lab2rgb(lab) perspėjimai apie neigiamas Z reikšmes
→ reiškia, kad kai kurios LAB→XYZ→sRGB konversijos patenka už gamuto ribų; skimage jas apkarpo.

Galimi klausimai ir rekomenduojami atsakymai
Q: Kodėl LAB, o ne RGB?
A: LAB atskiria šviesumą (L) nuo spalvos (a/b), todėl modelis prognozuoja tik 2 kanalus vietoje 3 ir gali geriau fokusuotis į spalvą.

Q: Kodėl naudojate L1 loss, o ne L2?
A: L1 mažiau jautrus išskirtinėms reikšmėms ir dažnai duoda ryškesnius, mažiau sulietus rezultatus.

Q: Kodėl normalizuojate a/b su 127, o ne 128?
A: Tai implementacijos pasirinkimas; skimage diapazonas yra [-128,127], todėl 127 suteikia saugų ir simetrišką skalavimą.

Q: Kas sukelia lab2rgb perspėjimus?
A: Kai prognozuotos spalvos patenka už sRGB gamuto ribų — skimage jas apkarpo.

Q: Kaip vertinate spalvinimo kokybę?
A: PSNR/SSIM lygina rekonstruotą RGB su originalu; taip pat naudojama vizualinė analizė.

Q: Kaip valdote persimokymą?
A: augmentacija, validacijos rinkinys, early stopping logika, weight decay, LR scheduler.

Gynybos scenarijus / trumpas pristatymas (1–2 minutės)
Tikslas: iš juodai balto L kanalo prognozuoti spalvų kanalus a/b.

Duomenų pipeline:
RGB → LAB → L į modelį → prognozuojami ab → denormalizacija → RGB.

Treniruotė: L1 loss ant ab, metrikos RGB erdvėje.

Dizaino pasirinkimai:
LAB erdvė, U‑Net architektūra, L1 loss, LR scheduler, early stopping.

Komandų santrauka
Code
python train.py      # pradėti treniravimą
python evaluate.py   # paleisti vertinimo skriptą
Greiti atsakymai (vienos eilutės)
LAB konversijos: rgb2lab / lab2rgb (skimage).

Diapazonai: L ∈ [0,100], a/b ∈ [-128,127].

Normalizacija: L/100, ab/127.

Modelio išėjimas: 2 kanalai (ab).

Metrikos: PSNR/SSIM su data_range=1.0.
