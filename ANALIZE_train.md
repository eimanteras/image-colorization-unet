🟦 1. Failo antraštė ir importai
Eilutės 1–12
python
"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
...
"""
Ką daro:  
Tai daugiaeilė dokumentacijos eilutė (docstring), aprašanti failo paskirtį.

Kodėl reikia:  
Padeda komisijai ir kitiems programuotojams suprasti failo funkciją.

Gynime sakyti:  
„train.py yra pagrindinis mokymo ciklo failas, kuriame vyksta treniravimas, validacija ir metrikų skaičiavimas.“

Eilutės 14–27
python
import os
import time
import numpy as np
import torch
...
from tqdm import tqdm
Ką daro:  
Importuoja visas reikalingas bibliotekas:

os, time – failų sistema ir laiko matavimas

numpy – skaičiavimai

torch – neuroniniai tinklai

skimage – PSNR/SSIM ir LAB→RGB

matplotlib – vizualizacijos

tqdm – progreso juosta

Kodėl reikia:  
Visi šie moduliai naudojami treniravimui, metrikoms, vizualizacijoms.

Galimos klaidos:  
Trūkstant skimage → SSIM neveiks.

🟦 2. Pagalbinės funkcijos
2.1. lab_to_rgb_image
Eilutės 36–73
python
def lab_to_rgb_image(L_norm, ab_norm):
    ...
Ką daro:  
Konvertuoja modelio išėjimą (L + ab) į RGB vaizdą.

Kodėl reikia:  
Modelis dirba LAB erdvėje, bet žmogus mato RGB.

Svarbiausi žingsniai:

.detach().cpu().numpy() – atjungia nuo grafiko ir perkelia į CPU

L_norm * 100 – denormalizuoja L

ab_norm * 127 – denormalizuoja ab

np.clip – apsaugo nuo LAB ribų pažeidimo

lab2rgb – konvertuoja į RGB

np.clip(rgb, 0, 1) – užtikrina teisingą diapazoną

Galimos problemos:

lab2rgb gali išmesti perspėjimus dėl gamuto ribų.

Gynime sakyti:  
„Kadangi modelis prognozuoja spalvą LAB erdvėje, turiu konvertuoti į RGB vizualizacijai. Funkcija denormalizuoja kanalus ir naudoja skimage.lab2rgb.“

2.2. compute_metrics
Eilutės 76–113
python
def compute_metrics(pred_ab, true_ab, L):
    ...
Ką daro:  
Skaičiuoja MSE, PSNR, SSIM kiekvienam batch elementui.

Kodėl reikia:  
Tai pagrindinės spalvinimo kokybės metrikos.

Svarbiausi momentai:

MSE – pikselių lygio klaida

PSNR – signalo ir triukšmo santykis

SSIM – struktūrinis panašumas (naudojamas channel_axis=2)

Gynime sakyti:  
„Metrikas skaičiuoju RGB erdvėje, nes tai atspindi realų vizualinį rezultatą.“

🟦 3. Treniruotės epocha
3.1. train_one_epoch
Eilutės 121–165
python
def train_one_epoch(...):
    model.train()
    ...
Ką daro:  
Vykdo vieną treniravimo epochą.

Žingsniai:

model.train() – įjungia dropout, batchnorm mokymo režimą

optimizer.zero_grad() – išvalo gradientus

pred_ab = model(L_batch) – forward

loss = criterion(pred_ab, ab_batch) – L1 loss

loss.backward() – backpropagation

clip_grad_norm_ – apsauga nuo gradientų sprogimo

optimizer.step() – atnaujina svorius

Gynime sakyti:  
„Tai standartinis PyTorch treniravimo ciklas su gradientų karpymu stabilumui.“

🟦 4. Validacijos epocha
4.1. validate
Eilutės 173–214
python
@torch.no_grad()
def validate(...):
    model.eval()
Ką daro:  
Atlieka validaciją be gradientų.

Svarbu:

@torch.no_grad() – taupo atmintį

model.eval() – išjungia dropout

Skaičiuoja loss + MSE/PSNR/SSIM

Gynime sakyti:  
„Validacijoje neskaičiuoju gradientų, todėl procesas greitesnis ir stabilesnis.“

🟦 5. Vizualizacija
5.1. save_sample_results
Eilutės 222–281
python
def save_sample_results(...):
    ...
Ką daro:  
Išsaugo 3 stulpelių palyginimą:

Grayscale L

Modelio RGB

Tikras RGB

Kodėl reikia:  
Tai privaloma pagal užduotį ir labai naudinga gynybai.

Gynime sakyti:  
„Kiekvienoje epochoje išsaugau vizualinius rezultatus, kad galėčiau stebėti modelio progresą.“

🟦 6. Pagrindinis mokymo ciklas
6.1. train(config)
Eilutės 289–392
python
def train(config):
    ...
Ką daro:  
Tai visas mokymo pipeline:

Pasirenka įrenginį (CPU/GPU)

Įkelia duomenis

Inicializuoja modelį

Sukuria optimizatorių

Sukuria LR scheduler

Vykdo epochų ciklą

Atlieka early stopping

Saugo geriausią modelį

Saugo vizualizacijas

Saugo mokymo istorijos grafikus

Svarbiausi momentai:

ReduceLROnPlateau – mažina LR, kai val_loss negerėja

early stopping – stabdo, jei 5 epochas nėra pagerėjimo

best_model.pth – išsaugomas geriausias modelis

Gynime sakyti:  
„Mokymo ciklas turi LR scheduler, early stopping ir automatinį geriausio modelio išsaugojimą.“

🟦 7. Grafikai
7.1. plot_training_history
Eilutės 395–441
python
def plot_training_history(...):
    ...
Ką daro:  
Nubraižo 4 grafikus:

Train vs Val loss

PSNR

SSIM

MSE

Kodėl reikia:  
Vizualiai parodo modelio progresą.

🟦 8. Paleidimas
8.1. if __name__ == '__main__':
Eilutės 448–476
python
if __name__ == '__main__':
    CONFIG = {...}
    train(CONFIG)
Ką daro:

Apibrėžia konfigūraciją

Paleidžia mokymą

Gynime sakyti:  
„Konfigūracija yra aiškiai atskirta, todėl lengva keisti parametrus.“
