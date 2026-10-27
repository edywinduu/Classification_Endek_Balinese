import io
import time
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import timm
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

# ==============================================================================
# 1. KONFIGURASI PATH & DEVICE
# ==============================================================================
CORE_DIR = Path(__file__).resolve().parent
MODELS_DIR = CORE_DIR / "outputs" / "models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_CLASSES = ["dekoratif", "fauna", "flora", "geometris"]
DEFAULT_IMAGENET_MEAN = [0.485, 0.456, 0.406]
DEFAULT_IMAGENET_STD = [0.229, 0.224, 0.225]
EVAL_RESIZE_SIZE = 416
EVAL_CROP_SIZE = 384

MODEL_REGISTRY_PATHS: Dict[str, Path] = {
    "efficientnetv2_s": MODELS_DIR / "efficientnetv2_s" / "best_model.pth",
    "resnet50": MODELS_DIR / "resnet50" / "best_model.pth",
}

DEFAULT_ARCHITECTURES: Dict[str, str] = {
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "resnet50": "resnet50.a1_in1k",
}

# Cache model yang sudah dimuat di memori
LOADED_MODELS: Dict[str, Dict[str, Any]] = {}


# ==============================================================================
# 2. FUNGSI PEMUATAN MODEL & PREPROCESSING
# ==============================================================================
def build_eval_transform(
    mean: list = DEFAULT_IMAGENET_MEAN,
    std: list = DEFAULT_IMAGENET_STD,
) -> transforms.Compose:
    """Pipeline preprocessing deterministik sesuai konfigurasi evaluasi (416 -> 384)."""
    return transforms.Compose([
        transforms.Resize(EVAL_RESIZE_SIZE),
        transforms.CenterCrop(EVAL_CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def load_classifier(model_key: str = "efficientnetv2_s") -> Dict[str, Any]:
    """Memuat checkpoint (.pth) ke dalam arsitektur timm dan menyimpannya di cache."""
    model_key = model_key.lower().strip()
    if model_key not in MODEL_REGISTRY_PATHS:
        raise ValueError(
            f"Model '{model_key}' tidak dikenali. Gunakan salah satu dari: {list(MODEL_REGISTRY_PATHS.keys())}"
        )

    if model_key in LOADED_MODELS:
        return LOADED_MODELS[model_key]

    ckpt_path = MODEL_REGISTRY_PATHS[model_key]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"File checkpoint model tidak ditemukan di: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)

    # Ekstrak metadata dari checkpoint (atau fallback ke default)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        arch_name = checkpoint.get("architecture", DEFAULT_ARCHITECTURES[model_key])
        classes = checkpoint.get("classes", DEFAULT_CLASSES)
        mean = checkpoint.get("imagenet_mean", DEFAULT_IMAGENET_MEAN)
        std = checkpoint.get("imagenet_std", DEFAULT_IMAGENET_STD)
        best_epoch = checkpoint.get("epoch", None)
        state_dict = checkpoint["model_state_dict"]

        model = timm.create_model(arch_name, pretrained=False, num_classes=len(classes))
        model.load_state_dict(state_dict)
    elif isinstance(checkpoint, torch.nn.Module):
        model = checkpoint
        arch_name = DEFAULT_ARCHITECTURES[model_key]
        classes = DEFAULT_CLASSES
        mean = DEFAULT_IMAGENET_MEAN
        std = DEFAULT_IMAGENET_STD
        best_epoch = None
    else:
        raise RuntimeError(f"Format checkpoint pada {ckpt_path} tidak valid.")

    model = model.to(DEVICE)
    model.eval()

    transform = build_eval_transform(mean=mean, std=std)

    bundle = {
        "model_key": model_key,
        "architecture": arch_name,
        "best_epoch": best_epoch,
        "classes": classes,
        "transform": transform,
        "model": model,
    }
    LOADED_MODELS[model_key] = bundle
    return bundle


def run_single_inference(image: Image.Image, model_key: str = "efficientnetv2_s") -> Dict[str, Any]:
    """Menjalankan preprocessing dan inferensi probabilitas Softmax pada 1 gambar PIL."""
    bundle = load_classifier(model_key)
    model = bundle["model"]
    transform = bundle["transform"]
    classes = bundle["classes"]

    t0 = time.perf_counter()

    # Preprocessing gambar -> Tensor [1, 3, 384, 384]
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Forward pass & Softmax
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    inference_time_ms = (time.perf_counter() - t0) * 1000.0

    # Urutkan indeks kelas dari probabilitas tertinggi
    sorted_indices = np.argsort(probs)[::-1]
    top1_idx = int(sorted_indices[0])
    top2_idx = int(sorted_indices[1])

    top1_class = classes[top1_idx]
    top1_prob = float(probs[top1_idx])
    top2_class = classes[top2_idx]
    top2_prob = float(probs[top2_idx])

    margin = float(top1_prob - top2_prob)
    entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))

    probabilities_dict = {
        cls_name: round(float(probs[idx]), 6)
        for idx, cls_name in enumerate(classes)
    }

    return {
        "model_key": bundle["model_key"],
        "architecture": bundle["architecture"],
        "predicted_class": top1_class,
        "confidence": round(top1_prob, 6),
        "confidence_percent": round(top1_prob * 100.0, 2),
        "top2_class": top2_class,
        "top2_confidence": round(top2_prob, 6),
        "margin": round(margin, 6),
        "entropy_bits": round(entropy, 4),
        "probabilities": probabilities_dict,
        "inference_time_ms": round(inference_time_ms, 2),
    }


async def read_pil_image(file: UploadFile) -> Image.Image:
    """Membaca dan memvalidasi file unggahan menjadi objek PIL Image RGB."""
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"File bukan gambar yang valid: {exc}")


# ==============================================================================
# 3. INISIALISASI FASTAPI & ENDPOINTS
# ==============================================================================
app = FastAPI(
    title="Endek Bali Motif Classification API",
    description="API Inferensi Klasifikasi 4 Kelas Motif Kain Tenun Endek Bali (EfficientNetV2-S & ResNet50)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def preload_default_model():
    """Preload model utama (EfficientNetV2-S) saat server dinyalakan."""
    for key in MODEL_REGISTRY_PATHS:
        if MODEL_REGISTRY_PATHS[key].exists():
            load_classifier(key)


@app.get("/health")
async def health_check():
    """Endpoint pengecekan status server dan ketersediaan model."""
    return {
        "status": "ok",
        "device": str(DEVICE),
        "loaded_models": list(LOADED_MODELS.keys()),
        "available_checkpoints": {
            k: v.exists() for k, v in MODEL_REGISTRY_PATHS.items()
        },
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form(default=None),
    model_query: Optional[str] = Query(default=None, alias="model"),
):
    """
    Endpoint utama prediksi motif Endek untuk integrasi dengan Laravel.
    Secara default menggunakan 'efficientnetv2_s', atau dapat memilih 'resnet50'
    melalui form-data `model_name` maupun query param `?model=resnet50`.
    """
    selected_model = (model_name or model_query or "efficientnetv2_s").lower().strip()

    # 1. Baca gambar yang dikirim dari Laravel
    image = await read_pil_image(file)

    # 2 & 3. Jalankan preprocessing (Resize 416 -> CenterCrop 384 -> Normalize) & prediksi
    try:
        result = run_single_inference(image, model_key=selected_model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    # 4. Kembalikan hasil prediksi dalam bentuk JSON ke Laravel
    return {
        "status": "success",
        "filename": file.filename,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "confidence_percent": result["confidence_percent"],
        "probabilities": result["probabilities"],
        "metrics": {
            "top2_class": result["top2_class"],
            "top2_confidence": result["top2_confidence"],
            "margin": result["margin"],
            "entropy_bits": result["entropy_bits"],
            "inference_time_ms": result["inference_time_ms"],
        },
        "model_info": {
            "model_key": result["model_key"],
            "architecture": result["architecture"],
            "device": str(DEVICE),
        },
    }


@app.post("/predict/compare")
async def predict_compare(file: UploadFile = File(...)):
    """
    Endpoint untuk membandingkan hasil prediksi EfficientNetV2-S dan ResNet50
    secara bersamaan pada satu gambar yang sama.
    """
    image = await read_pil_image(file)

    try:
        effnet_res = run_single_inference(image, model_key="efficientnetv2_s")
        resnet_res = run_single_inference(image, model_key="resnet50")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "status": "success",
        "filename": file.filename,
        "agreement": effnet_res["predicted_class"] == resnet_res["predicted_class"],
        "results": {
            "efficientnetv2_s": effnet_res,
            "resnet50": resnet_res,
        },
    }
