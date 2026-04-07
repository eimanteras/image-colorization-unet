"""
Vaizdų nuspalvinimo (Image Colorization) projektas
Autorius: [Eimantas Šostakas]
LSP numeris: [2016600]
Variantas: OpenImages V6 (gamtos / miesto vaizdai)
Versija: 1.0

Failas: api.py
Aprašymas: REST API (Flask) modelio iškviečiam per HTTP.
           Papildomi balai P2: vartotojo sąsaja per REST API.

Paleidimas:
    pip install flask flask-cors pillow
    python api.py

Endpoint:
    POST /colorize   - priima grayscale nuotrauką, grąžina nuspalvintą
    GET  /health     - patikrina ar API veikia
"""

import io
import base64
import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from model import ColorizationUNet
from train import lab_to_rgb_image


# ---------------------------------------------------------------------------
# Modelio įkėlimas (vieną kartą paleidžiant serverį)
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)  # Leidžiame cross-origin requests (reikalinga frontendui)

# Globalus kintamasis - modelis kraunamas vieną kartą
_model  = None
_device = None


def get_model(checkpoint_path: str = './checkpoints/best_model.pth'):
    """
    Lazy loading - modelis įkeliamas tik pirmą kartą kai prireikia.
    Tokiu būdu serveris startuoja greičiau.
    """
    global _model, _device

    if _model is None:
        _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  Kraunamas modelis iš: {checkpoint_path}")
        print(f"  Įrenginys: {_device}")

        checkpoint = torch.load(checkpoint_path, map_location=_device)
        base_ch    = checkpoint.get('config', {}).get('base_channels', 64)

        _model = ColorizationUNet(base_channels=base_ch).to(_device)
        _model.load_state_dict(checkpoint['model_state_dict'])
        _model.eval()

        print(f"  Modelis įkeltas sėkmingai! (epocha: {checkpoint.get('epoch', '?')})")

    return _model, _device


def preprocess_image(image_bytes: bytes, image_size: int = 256) -> torch.Tensor:
    """
    Paruošia nuotrauką inferencijai.

    Veiksmai:
    1. Bytes → PIL Image (RGB)
    2. Keičia dydį
    3. RGB → L*a*b*
    4. Normalizuoja L kanalą
    5. Grąžina tensor [1, 1, H, W]
    """
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((image_size, image_size), Image.LANCZOS)

    img_np  = np.array(img, dtype=np.float32) / 255.0
    img_lab = rgb2lab(img_np).astype(np.float32)

    L_norm = img_lab[:, :, 0:1] / 100.0
    L_tensor = torch.from_numpy(L_norm).permute(2, 0, 1).unsqueeze(0)  # [1, 1, H, W]

    return L_tensor


def tensor_to_pil(L_tensor: torch.Tensor, ab_tensor: torch.Tensor) -> Image.Image:
    """
    Konvertuoja modelio išvestį į PIL Image.
    """
    rgb = lab_to_rgb_image(L_tensor[0].cpu(), ab_tensor[0].cpu())
    rgb_uint8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(rgb_uint8)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.route('/health', methods=['GET'])
def health():
    """
    Sveikatos patikrinimas - grąžina ar API veikia.

    Request: GET /health
    Response: { "status": "ok", "device": "cuda/cpu" }
    """
    return jsonify({
        'status': 'ok',
        'device': str(torch.device('cuda' if torch.cuda.is_available() else 'cpu')),
        'model_loaded': _model is not None
    })


@app.route('/colorize', methods=['POST'])
def colorize():
    """
    Pagrindinis endpoint: nuspalvina nuotrauką.

    Request:
        POST /colorize
        Content-Type: multipart/form-data
        Body: file=<nuotrauka>

    Response (sėkmingas):
        {
            "success": true,
            "colorized_image": "<base64 PNG>",
            "grayscale_image": "<base64 PNG>",
            "width": 256,
            "height": 256
        }

    Response (klaida):
        { "success": false, "error": "Klaidos pranešimas" }
    """
    # Tikriname ar pateiktas failas
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Nepateiktas failas (laukas: file)'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'Failas tuščias'}), 400

    try:
        # Nuskaitome failo turinį
        image_bytes = file.read()

        # Įkeliame modelį (lazy)
        model, device = get_model()

        # Paruošiame nuotrauką
        L_tensor = preprocess_image(image_bytes).to(device)

        # Inferencija
        with torch.no_grad():
            pred_ab = model(L_tensor)

        # Nuspalvintas rezultatas → PIL Image
        colored_pil   = tensor_to_pil(L_tensor.cpu(), pred_ab.cpu())
        grayscale_pil = Image.fromarray(
            (L_tensor[0, 0].cpu().numpy() * 255).astype(np.uint8)
        )

        # PIL → base64 (siunčiama per JSON)
        def pil_to_base64(img: Image.Image) -> str:
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            return base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({
            'success':          True,
            'colorized_image':  pil_to_base64(colored_pil),
            'grayscale_image':  pil_to_base64(grayscale_pil),
            'width':            colored_pil.width,
            'height':           colored_pil.height,
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/colorize_url', methods=['POST'])
def colorize_url():
    """
    Alternatyvus endpoint: priima base64 koduotą nuotrauką JSON.

    Request:
        POST /colorize_url
        Content-Type: application/json
        Body: { "image_base64": "<base64 PNG arba JPEG>" }
    """
    data = request.get_json()
    if not data or 'image_base64' not in data:
        return jsonify({'success': False, 'error': 'Trūksta image_base64 lauko'}), 400

    try:
        image_bytes = base64.b64decode(data['image_base64'])
        model, device = get_model()
        L_tensor = preprocess_image(image_bytes).to(device)

        with torch.no_grad():
            pred_ab = model(L_tensor)

        colored_pil = tensor_to_pil(L_tensor.cpu(), pred_ab.cpu())

        buf = io.BytesIO()
        colored_pil.save(buf, format='PNG')
        result_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({'success': True, 'colorized_image': result_b64})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ---------------------------------------------------------------------------
# Paleidimas
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  VAIZDŲ NUSPALVINIMO REST API")
    print("=" * 50)
    print("  Endpoints:")
    print("    GET  http://localhost:5000/health")
    print("    POST http://localhost:5000/colorize  (form-data: file=...)")
    print("=" * 50 + "\n")

    # Iš karto įkeliame modelį (ne lazy), kad pirmoji užklausa būtų greita
    get_model()

    app.run(host='0.0.0.0', port=5000, debug=False)
