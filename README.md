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

Gynimo paruošimas — visų failų analizė
Nesijaudink, eisime per viską nuosekliai. Kiekvienas failas turi aiškią rolę — kai suprasi kas už ką atsakingas, atsakinėti bus daug lengviau.

📁 dataset.py — Duomenų paruošimas
Failo esmė

„Šis failas atsakingas už tai, kad nuotraukos būtų teisingai įkeltos ir paruoštos modeliui. Jis konvertuoja spalvotas RGB nuotraukas į L*a*b* spalvų erdvę ir atskiria ryškumo kanalą (L) nuo spalvų kanalų (a*, b*)."


Kodo skaidymas blokais
Klasė ColorizationDataset
Dėstytojo klausimas: „Ką daro ši klasė?"

Tavo atsakymas: Tai yra duomenų rinkinys — objektas, kuris žino kaip atidaryti kiekvieną nuotrauką iš aplanko ir paruošti ją tinkama forma modeliui. Jis tarsi tarpininkas tarp failo sistemos ir modelio mokymo.


Dėstytojo klausimas: „Kodėl jūs naudojate L*a*b* spalvų erdvę, o ne RGB?"

Tavo atsakymas: Nes L*a*b* erdvėje ryškumas (L) ir spalva (a*, b*) yra atskirti. Tai reiškia, kad modelis gauna tik L kanalą (tai yra grayscale nuotrauka) ir turi išmokti nuspėti tik du spalvų kanalus — a* ir b*. Jei dirbtuме RGB erdvėje, modelis turėtų nuspėti tris tarpusavyje susijusius kanalus, kas yra daug sunkiau.


Dėstytojo klausimas: „Ką daro __getitem__ metodas?"

Tavo atsakymas: Tai yra metodas, kuris paleidžiamas kiekvieną kartą, kai reikia gauti vieną nuotrauką. Jis:

Atidaro nuotrauką iš disko
Pakeičia jos dydį į 256×256
Pritaiko augmentaciją (jei įjungta)
Konvertuoja RGB → L*a*b*
Normalizuoja reikšmes
Grąžina L kanalą (įvestis) ir ab kanalus (tikslas)



Dėstytojo klausimas: „Kas yra augmentacija ir kodėl ją naudojate?"

Tavo atsakymas: Augmentacija — tai dirbtinis duomenų papildymas. Mes nekeičiame pradinių nuotraukų, o kiekvieną epochą šiek tiek jas modifikuojame — pvz., apverčiame horizontaliai arba truputį apkerpame. Taip modelis mato „skirtingas" nuotraukas ir geriau generalizuoja — nesimoko atmintinai.


Funkcija create_dataloaders
Dėstytojo klausimas: „Kaip jūs padalinote duomenis į mokymo ir validacijos aibes?"

Tavo atsakymas: Naudojome random_split — atsitiktinai atskiriame 20% nuotraukų validacijai, o 80% lieka mokymui. seed=42 užtikrina, kad kiekvieną kartą padalijimas būtų vienodas — tai svarbu atkartojamumui.


Dėstytojo klausimas: „Kas yra DataLoader ir kodėl jis naudojamas?"

Tavo atsakymas: DataLoader automatiškai sujungia atskirus pavyzdžius į batchus — grupes. Modelis mokosi ne po vieną nuotrauką, o po 4 vienu metu (batch_size=4). Jis taip pat pasirūpina, kad mokymo metu pavyzdžiai būtų sumaišyti atsitiktine tvarka (shuffle=True).


⚠️ „Pavojingos" eilutės
1. Normalizavimas:
pythonab_channels = img_lab[:, :, 1:3] / 127.0

Jei paklaustų: a* ir b* kanalų reikšmės yra [-128, 127]. Daliname iš 127, kad gautume reikšmes apytiksliai [-1, 1]. Modelio išvesties aktyvavimo funkcija Tanh taip pat duoda [-1, 1], todėl skalės sutampa.

2. Dimensijų keitimas:
pythonL_tensor = torch.from_numpy(L_channel).permute(2, 0, 1)

Jei paklaustų: numpy masyvas saugomas formatu [aukštis, plotis, kanalai], bet PyTorch nori [kanalai, aukštis, plotis]. permute(2, 0, 1) tiesiog perdėlioja dimensijų tvarką — trečia tampa pirma, pirma — antra, antra — trečia.

3. Augmentacija tik mokymo aibei:
pythontrain_dataset.dataset.augment = True

Jei paklaustų: Po random_split abi aibės naudoja tą patį dataset objektą, todėl mes rankiniu būdu įjungiame augmentaciją tik mokymo daliai. Validacijos nuotraukos turi likti nepakeistos — kitaip metrikos būtų nesąžiningos.


Žodynėlis
TerminasReikšmėDatasetObjektas, kuris žino kur nuotraukos ir kaip jas paruoštiDataLoaderAutomatiškai grubuoja pavyzdžius į batchus ir maišoBatchGrupė nuotraukų, apdorojamų vienu metuAugmentacijaDirbtinis duomenų kiekio didinimas modifikuojant nuotraukasL*a*b*Spalvų erdvė, kur L=ryškumas, a* ir b*=spalvapermutePyTorch funkcija dimensijų tvarkos keitimuirandom_splitAtsitiktinis duomenų padalijimas į dvi aibes


📁 model.py — U-Net architektūra
Failo esmė

„Šis failas apibrėžia neuroninio tinklo architektūrą — U-Net. Jis nusako, kaip grayscale nuotrauka (L kanalas) praeina per tinklą ir kaip gaunama spalvų informacija (a*, b* kanalai)."


Kodo skaidymas blokais
Klasė ConvBlock
Dėstytojo klausimas: „Kas yra šis bazinis blokas ir iš ko jis susideda?"

Tavo atsakymas: Tai yra pagrindinis statybinis blokas — mažiausia kartojama dalis. Jis sudarytas iš dviejų konvoliucijos sluoksnių, po kiekvieną eina BatchNorm ir ReLU. Du konvoliucijos sluoksniai leidžia geriau išgauti požymius nei vienas.


Dėstytojo klausimas: „Kodėl naudojate BatchNorm?"

Tavo atsakymas: BatchNorm normalizuoja aktyvacijas tarp sluoksnių — neleidžia, kad reikšmės taptų labai didelės arba labai mažos. Tai stabilizuoja mokymą ir leidžia naudoti didesnį learning rate. Taip pat šiek tiek mažina overfitting riziką.


Dėstytojo klausimas: „Kodėl ReLU, o ne kita aktyvavimo funkcija?"

Tavo atsakymas: ReLU yra paprasčiausia ir greičiausia — ji tiesiog pasalina visas neigiamas reikšmes: f(x) = max(0, x). Ji sprendžia vadinamą vanishing gradient problemą, kuri kyla su senesniomis funkcijomis kaip sigmoid.


Klasė EncoderBlock
Dėstytojo klausimas: „Ką daro enkoderio blokas?"

Tavo atsakymas: Enkoderis „suspaudžia" vaizdą — mažina erdvinę rezoliuciją (plotį ir aukštį), bet didina kanalų skaičių. MaxPool2d(2) perpus sumažina dydį. Tai leidžia modeliui suprasti bendrą vaizdą, o ne tik lokalias detales. Svarbu: prieš MaxPool išsaugome požymius — jie vėliau naudojami skip connections.


Klasė DecoderBlock
Dėstytojo klausimas: „Ką daro dekoderio blokas ir kas yra skip connection?"

Tavo atsakymas: Dekoderis daro atvirkštinį procesą — padidina rezoliuciją atgal iki originalaus dydžio. ConvTranspose2d yra „atvirkštinis" konvoliucijos operatorius — jis dvigubina aukštį ir plotį. Skip connection — tai tiltas tarp enkoderio ir dekoderio: mes sujungiame (concat) giliojo sluoksnio informaciją su atitinkamo enkoderio lygio informacija. Taip išsaugome detalias erdvines detales, kurios prarandamos einant giliau.


Pagrindinė klasė ColorizationUNet
Dėstytojo klausimas: „Apibūdinkite savo modelio architektūrą."

Tavo atsakymas: Modelis turi U raidės formą — todėl ir pavadinimas U-Net. Enkoderis (kairė pusė) mažina rezoliuciją keturiais lygiais: 1→64→128→256→512 kanalų, tuo pačiu perpus mažinant dydį kiekviename lygyje. Giliausias taškas — bottleneck — apdoroja 512→1024 kanalų, mažiausio dydžio reprezentaciją. Dekoderis (dešinė pusė) simetriška atkuria dydį, naudodamas skip connections. Galinis sluoksnis — 1×1 konvoliucija su Tanh — išveda 2 kanalus (a*, b*).


Dėstytojo klausimas: „Kodėl paskutiniame sluoksnyje Tanh, o ne ReLU?"

Tavo atsakymas: Nes mums reikia išvesties diapazone [-1, 1], kuris atitinka normalizuotus a* ir b* kanalus. Tanh funkcija visada grąžina reikšmes [-1, 1]. ReLU pjauna neigiamas reikšmes, o spalvoms reikia ir neigiamų reikšmių (pvz., žalia spalva a* kanale yra neigiama).


⚠️ „Pavojingos" eilutės
1. Skip connection sujungimas:
pythonx = torch.cat([x, skip], dim=1)

Jei paklaustų: cat sujungia du tensorius palei kanalų dimensiją (dim=1). Jei dekoderio tensor turi 512 kanalų, o skip — 512, po sujungimo gauname 1024 kanalų. Todėl ConvBlock gauna out_channels * 2 kanalų.

2. Dydžių koregavimas:
pythonif x.shape != skip.shape:
    skip = skip[:, :, :x.shape[2], :x.shape[3]]

Jei paklaustų: Kai paveikslėlio dydis nėra lygi 2 laipsnio skaičius (pvz., 257), apvalinimas gali sukelti 1 pikselio skirtumą. Ši eilutė tiesiog apkarpoma skip tensor iki tokio paties dydžio kaip x — kad cat galėtų veikti.

3. 1×1 konvoliucija išvestyje:
pythonnn.Conv2d(c, 2, kernel_size=1)

Jei paklaustų: 1×1 konvoliucija nekeičia erdvinių dimensijų (aukščio/pločio), tik kanalų skaičiaus — iš 64 iki 2. Tai efektyvus būdas „sutraukti" informaciją į galutinę išvestį.


Žodynėlis
TerminasReikšmėKonvoliucija (Conv2d)Operacija, kuri ieško lokalių požymių naudodama filtrąMaxPool2dPerpus sumažina dydį, palikdamas didžiausią reikšmę kiekvienoje srityjeConvTranspose2dAtvirkštinė konvoliucija — dvigubina erdvinį dydįSkip connectionTiesioginis ryšys tarp enkoderio ir dekoderio to paties lygioBottleneckGiliausias, mažiausios rezoliucijos tinklo lygisTanhAktyvavimo funkcija grąžinanti reikšmes [-1, 1]catTensorių sujungimas palei nurodytą dimensiją


📁 train.py — Modelio mokymas
Failo esmė

„Šis failas vykdo patį modelio mokymą — per kiekvieną epochą pateikia duomenis modeliui, apskaičiuoja nuostolį, atnaujina svorius ir stebi metrikas (PSNR, SSIM, MSE)."


Kodo skaidymas blokais
Funkcija lab_to_rgb_image
Dėstytojo klausimas: „Kam naudojama ši pagalbinė funkcija?"

Tavo atsakymas: Ši funkcija reikalinga metrikų skaičiavimui ir vizualizacijai. Ji atlieka atvirkštinį procesą — iš modelio išvestų normalizuotų a*, b* kanalų ir L kanalo atkuria RGB vaizdą, kurį galima palyginti su originalu.


Funkcija compute_metrics
Dėstytojo klausimas: „Kokias metrikas skaičiuojate ir ką jos reiškia?"

Tavo atsakymas:

MSE (Mean Squared Error) — vidutinis kvadratinis skirtumas tarp prognozuotų ir tikrų pikselių. Kuo mažesnis, tuo geriau.
PSNR (Peak Signal-to-Noise Ratio) — matuojamas decibelais. Kuo didesnis, tuo geriau. 30+ dB laikomas geru rezultatu.
SSIM (Structural Similarity) — matuoja struktūrinį panašumą [0..1]. Artimas 1 reiškia, kad vaizdai labai panašūs ne tik pikseliais, bet ir pagal kontūrus ir tekstūras.



Funkcija train_one_epoch
Dėstytojo klausimas: „Apibūdinkite mokymo žingsnius per vieną batch."

Tavo atsakymas: Kiekvienam batch atliekami 5 žingsniai:

zero_grad() — išvalome gradientus iš ankstesnio batch, kad nesikauiptų
Forward pass — modelis gauna L kanalą ir prognozuoja a*, b*
Loss skaičiavimas — L1Loss palygina prognozę su tikrosiomis reikšmėmis
backward() — apskaičiuojami gradientai (kaip keisti svorius)
optimizer.step() — svoriai atnaujinami



Dėstytojo klausimas: „Kodėl naudojate L1Loss, o ne MSELoss?"

Tavo atsakymas: L1Loss skaičiuoja vidutinį absoliutų skirtumą, o MSELoss — kvadratinį. L1 yra mažiau jautrus dideliems nuokrypiams (outliers) — jei vienas pikselis labai nuspėtas blogai, MSE jį labai stipriai „baudžia" (nes kvadratu), o L1 — proporcingai. Spalvinimo uždavinyje tai duoda stabilesnį mokymą.


Early stopping logika
Dėstytojo klausimas: „Kas yra early stopping ir kodėl jį naudojate?"

Tavo atsakymas: Early stopping — tai mechanizmas, kuris sustabdo mokymą kai modelis nebegerėja. Mes skaičiuojame kiek epochų iš eilės validacijos loss nesumažėjo (counter). Jei tai vyksta 5 epochas (patience=5) — mokymas sustabdomas. Tai apsaugo nuo overfitting ir taupo laiką.


Dėstytojo klausimas: „Kas yra ReduceLROnPlateau ir kam jis naudojamas?"

Tavo atsakymas: Tai learning rate scheduler — jis automatiškai sumažina mokymosi greitį, kai validacijos loss nusikeroja. patience=5 reiškia — palaukiam 5 epochas, factor=0.5 reiškia — sumažinam LR perpus. Tai padeda modeliui „surasti" tikslesnį minimumą, kai jis jau yra arti.


⚠️ „Pavojingos" eilutės
1. L*a*b atstatymas:
pythonL  = L_norm  * 100.0
ab = ab_norm * 127.0

Jei paklaustų: Tai atvirkštinis normalizavimas. Dataset etape mes dalijome iš 100 ir 127, čia dauginame atgal — kad gautume originalų L*a*b* diapazoną, reikalingą lab2rgb konversijai.

2. Gradient clipping:
pythontorch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

Jei paklaustų: Tai apriboja gradientų dydį — jei gradientas tampa labai didelis (vadinamasis „exploding gradient"), jis apkerpamas iki normos 1.0. Tai stabilizuoja mokymą — be šio, svoriai galėtų „sprogti" į didelius skaičius.

3. Du skirtingi best_val_loss kintamieji:
pythonbest_val_loss = float('inf')   # early stopping sekimui
best_save_loss = float('inf')  # modelio išsaugojimui

Jei paklaustų: best_val_loss seka ar modelis apskritai gerėja — skaičiuojame counter. best_save_loss naudojamas tik sprendimui ar išsaugoti checkpoint. Jie yra atskirti, nes logiškai tai dvi skirtingos operacijos.


Žodynėlis
TerminasReikšmėEpochaVienas pilnas praėjimas per visus mokymo duomenisLossSkaitmeninis matas, kiek modelio prognozė skiriasi nuo tiesosL1LossNuostolio funkcija skaičiuojanti vidutinį absoliutų skirtumąBackpropagationAlgoritmas gradientų skaičiavimui nuo išvesties atgal iki įvestiesGradientKryptis ir dydis, kiek keisti kiekvieną svorįAdamPopuliarus optimizatorius su adaptyviuoju learning rateLearning rate (LR)Kiek kiekvienu žingsniu keičiami modelio svoriaiEarly stoppingMokymo sustabdymas kai modelis nebegerėjaSchedulerAutomatiškai keičia learning rate mokymo eigojeCheckpointIšsaugotas modelio būsenos failas (.pth)


📁 evaluate.py — Modelio įvertinimas
Failo esmė

„Šis failas skirtas galutiniam modelio įvertinimui — įkelia išsaugotą checkpoint, paleidžia inferenciją ant visos testinės aibės, apskaičiuoja PSNR/SSIM/MSE metrikas ir išsaugo vizualinius rezultatus su trimis stulpeliais: grayscale įvestis, modelio rezultatas ir originalas."


Kodo skaidymas blokais
Funkcija evaluate_model
Dėstytojo klausimas: „Kaip jūs atliekate galutinį modelio testavimą?"

Tavo atsakymas: Įkeliame geriausią checkpoint (best_model.pth), nustatome modelį į eval() režimą ir paleidžiame inferenciją per visą validacijos aibę su torch.no_grad(). Kiekvienam batch apskaičiuojame PSNR, SSIM, MSE ir galutinis rezultatas — visų batch vidurkis.


Dėstytojo klausimas: „Kodėl model.eval() ir torch.no_grad()?"

Tavo atsakymas: model.eval() perjungia tam tikrus sluoksnius į testavimo režimą — pvz., BatchNorm naudoja viso duomenų rinkinio statistiką, o ne batch statistiką. torch.no_grad() išjungia gradientų skaičiavimą — mums jų nereikia, nes nesimokome, todėl tai taupo atmintį ir greitina procesą.


Funkcija colorize_single_image
Dėstytojo klausimas: „Kaip jūs nuspalvinate vieną nuotrauką atsiskaitymo metu?"

Tavo atsakymas: Ši funkcija skirta būtent tam — kai dėstytojas atsiųs testinę nuotrauką. Ji įkelia modelį, paruošia nuotrauką (RGB → L*a*b* → L kanalas), paleidžia modelį ir grąžina RGB rezultatą. Galima nurodyti output_path ir nuotrauka išsaugoma diske.


Vizualizacijos funkcija save_visual_comparison
Dėstytojo klausimas: „Ką išsaugo ši funkcija ir kodėl ji svarbi?"

Tavo atsakymas: Išsaugo lyginamąjį paveikslą su trimis stulpeliais — tai yra privalomas reikalavimas pagal užduotį. Kiekvienai nuotraukai rodoma: grayscale įvestis (tai ką gavo modelis), modelio nuspalvintas rezultatas ir originalas. Prie modelio rezultato taip pat pateikiamos to konkretaus pavyzdžio metrikos.


⚠️ „Pavojingos" eilutės
1. Checkpoint įkėlimas:
pythoncheckpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])

Jei paklaustų: torch.load nuskaito visą išsaugotą žodyną. load_state_dict įkelia tik modelio svorius į jau sukurtą modelio struktūrą. map_location=device užtikrina, kad checkpoint įkeltas ant GPU galima naudoti CPU ir atvirkščiai.

2. @torch.no_grad() dekoratorius:
python@torch.no_grad()
def evaluate_model(...)

Jei paklaustų: Tai Python dekoratorius — jis automatiškai apvynioja visą funkcijos turinį with torch.no_grad() bloku. Visi tensor operacijos viduje nevykdo gradientų skaičiavimo.


Žodynėlis
TerminasReikšmėCheckpointIšsaugotas modelio svorių failaseval() režimasTestavimo režimas — BatchNorm ir Dropout veikia kitaiptorch.no_grad()Blokuoja gradientų skaičiavimą — greičiau ir mažiau RAMInferencijaModelio paleidimas su naujais duomenimis (be mokymo)state_dictPyTorch žodynas su visais modelio svoriais


📁 api.py — REST API
Failo esmė

„Šis failas sukuria HTTP serverį (Flask), kuris leidžia išoriniams klientams — pvz., naršyklei — siųsti nuotraukas ir gauti nuspalvintus rezultatus. Tai įgyvendina papildomų balų P2 reikalavimą."


Kodo skaidymas blokais
Flask aplikacija ir CORS
Dėstytojo klausimas: „Kas yra Flask ir CORS?"

Tavo atsakymas: Flask yra Python biblioteka HTTP serverių kūrimui. CORS (Cross-Origin Resource Sharing) — tai naršyklės saugos mechanizmas, kuris pagal numatytąjį draudžia siųsti užklausas iš vieno adreso į kitą. Mes įjungiame CORS, nes mūsų HTML puslapis (pvz., index.html atidarytas tiesiogiai) siunčia užklausas į localhost:5000 — be CORS naršyklė jas blokuotų.


Lazy loading — get_model
Dėstytojo klausimas: „Kas yra lazy loading ir kodėl jį naudojate?"

Tavo atsakymas: Lazy loading — modelis įkeliamas ne iš karto kai serveris paleidžiamas, o tik pirmą kartą kai ateina užklausa. Mes naudojame globalų _model kintamąjį — jei jis None, įkeliame; jei jau įkeltas — tiesiog grąžiname. Tai taupo laiką serverio paleidimo metu.


Endpoint /colorize
Dėstytojo klausimas: „Kaip veikia pagrindinis endpoint?"

Tavo atsakymas: Klientas siunčia POST užklausą su nuotrauka (multipart/form-data). Serveris: įkeliama nuotrauka iš užklausos → konvertuojama į L kanalą → modelis prognozuoja a*, b* → suformuojamas RGB vaizdas → kodavimas į base64 formatą → grąžinama JSON su dviem vaizdais: grayscale ir nuspalvintu.


Dėstytojo klausimas: „Kodėl grąžinate vaizdą kaip base64, o ne kaip failą?"

Tavo atsakymas: JSON gali perduoti tik tekstą, todėl binarinį vaizdą koduojame į base64 — tai tekstinis vaizdų reprezentavimo formatas. Frontentas gauna šią eilutę ir tiesiogiai įkelia į <img> elementą su prefiksu data:image/png;base64,....


⚠️ „Pavojingos" eilutės
1. Base64 kodavimas:
pythonbase64.b64encode(buf.getvalue()).decode('utf-8')

Jei paklaustų: buf yra atminties buferis su PNG failo turiniu. b64encode konvertuoja baitus į base64 baitų seką. .decode('utf-8') paverčia į Python string — kad galėtų būti JSON lauke.

2. PIL → buferis:
pythonbuf = io.BytesIO()
img.save(buf, format='PNG')

Jei paklaustų: BytesIO yra atminties buferis — tarsi failas, bet RAM atmintyje. Mes išsaugome PNG į šį buferį, o ne į diską — greičiau ir nereikia šalinti failų po to.


Žodynėlis
TerminasReikšmėREST APIArchitektūra HTTP sąsajoms — klientas siunčia užklausas, serveris grąžina atsakymusEndpointKonkretus URL adresas, pvz. /colorize, /healthFlaskPython biblioteka HTTP serverio kūrimuiCORSNaršyklės saugos mechanizmas, kurį reikia išjungti tarp skirtingų adresųmultipart/form-dataHTTP užklausos tipas skirtas failų siuntimuibase64Būdas koduoti binarius duomenis kaip tekstąLazy loadingObjekto sukūrimas tik tada, kai jis pirmą kartą reikalingasBytesIORAM atminties buferis, veikiantis kaip failas


📁 downloader.py — Duomenų atsisiuntimas
Failo esmė

„Šis failas naudoja fiftyone biblioteką atsisiųsti nuotraukas iš OpenImages V6 duomenų rinkinio — konkrečiai gamtos ir miesto vaizdus pagal nurodytas klases."


Dėstytojo klausimas: „Kokį duomenų rinkinį naudojote ir kaip jį gavote?"

Tavo atsakymas: Naudojome OpenImages V6 — tai Google sukurtas didelis viešas vaizdų rinkinys. Atsisiuntimui naudojome fiftyone biblioteką, kuri leidžia filtruoti pagal klases — mes pasirinkome gamtos ir miesto vaizdus: medžiai, gėlės, pastatai, gatvės, kalnai ir t.t. Atsisiuntėme iki 1000 nuotraukų ir išsaugojome 256×256 dydžio.


Dėstytojo klausimas: „Kodėl pasirinkote būtent šias klases?"

Tavo atsakymas: Gamtos ir miesto vaizdai turi daug spalvų įvairovės — žalia augmenija, mėlynas dangus, ruda žemė, pilki pastatai. Tai padeda modeliui išmokti platų spalvų spektrą. Tuo pačiu šie vaizdai yra pakankamai struktūruoti — modeliui lengviau mokytis nei, pvz., abstrakčiame mene.


🎯 Galutiniai patarimai gynimui
Trys klausimai, kurių reikia labiausiai bijoti ir kaip atsakyti:

„Pakeiskite šią kodo eilutę" → Drąsiai keisk, bet pasakyk: „Jei pakeisiu / 127.0 į / 128.0, skalė šiek tiek pasikeis, bet rezultatas liks panašus, nes skirtumas minimalus."
„Kodėl jūsų modelis nuspalvina taip (prastas rezultatas)?" → „Vaizdų nuspalvinimas yra vienas sunkiausių uždavinių, nes yra daugiaprasmis — tas pats grayscale vaizdas gali turėti daug teisingų spalvotų variantų. Modelis mokosi vidutines spalvas, todėl rezultatai dažnai yra šiek tiek blanki."
„Ką daro ši konkreti eilutė?" → Neskubėk. Pasakyk: „Leiskite trumpai pagalvoti" — ir žingsnis po žingsnio paaiškink ką matai.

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
