from pathlib import Path
from io import BytesIO

import torch
import torch.nn as nn

from PIL import Image

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from torchvision import models, transforms


# ============================================================
# SIAM BALI GRADE CLOUD API
# ============================================================


# ============================================================
# PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_grade_model_v3.pth"
)


# ============================================================
# CONFIG
# ============================================================

CLASS_NAMES = [
    "A",
    "B",
    "C"
]

IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="SIAM Bali Grade API",
    description="Cloud API untuk klasifikasi Grade Siam Bali",
    version="1.0.0"
)


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("=" * 60)
    print("LOADING SIAM BALI MODEL")
    print("=" * 60)

    print(
        "Model:",
        MODEL_PATH
    )

    print(
        "Device:",
        DEVICE
    )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )


    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )


    # --------------------------------------------------------
    # MODEL ARCHITECTURE
    # --------------------------------------------------------

    model = models.mobilenet_v2(
        weights=None
    )


    # V3 menggunakan:
    #
    # classifier.1.0
    # classifier.1.1
    #
    # karena classifier.1 merupakan Sequential

    model.classifier[1] = nn.Sequential(

        nn.Dropout(
            p=0.2
        ),

        nn.Linear(
            model.last_channel,
            len(CLASS_NAMES)
        )
    )


    # --------------------------------------------------------
    # LOAD WEIGHTS
    # --------------------------------------------------------

    state_dict = checkpoint[
        "model_state_dict"
    ]


    missing, unexpected = (
        model.load_state_dict(
            state_dict,
            strict=False
        )
    )


    if missing:

        print()
        print(
            "WARNING - Missing keys:"
        )

        for key in missing:

            print(
                " ",
                key
            )


    if unexpected:

        print()
        print(
            "WARNING - Unexpected keys:"
        )

        for key in unexpected:

            print(
                " ",
                key
            )


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    model = model.to(
        DEVICE
    )

    model.eval()


    print()
    print(
        "Model berhasil dimuat."
    )

    print(
        "Classes:",
        CLASS_NAMES
    )

    print(
        "=" * 60
    )


    return model


# ============================================================
# GLOBAL MODEL
# ============================================================

model = load_model()


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_image(
    image: Image.Image
):

    # --------------------------------------------------------
    # RGB
    # --------------------------------------------------------

    image = image.convert(
        "RGB"
    )


    # --------------------------------------------------------
    # TRANSFORM
    # --------------------------------------------------------

    tensor = transform(
        image
    )


    tensor = tensor.unsqueeze(
        0
    )


    tensor = tensor.to(
        DEVICE
    )


    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            tensor
        )


        probabilities = (
            torch.softmax(
                output,
                dim=1
            )[0]
        )


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    confidence, index = (
        torch.max(
            probabilities,
            dim=0
        )
    )


    grade = CLASS_NAMES[
        index.item()
    ]


    return {

        "grade": grade,

        "confidence": round(
            float(
                confidence.item()
            ),
            6
        ),

        "probabilities": {

            "A": round(
                float(
                    probabilities[0].item()
                ),
                6
            ),

            "B": round(
                float(
                    probabilities[1].item()
                ),
                6
            ),

            "C": round(
                float(
                    probabilities[2].item()
                ),
                6
            )
        }
    }


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {

        "system":
            "SIAM Bali Grade API",

        "status":
            "online",

        "model":
            "MobileNetV2 V3",

        "classes":
            CLASS_NAMES,

        "device":
            str(DEVICE)

    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {

        "status":
            "healthy",

        "model":
            "loaded",

        "model_exists":
            MODEL_PATH.exists(),

        "device":
            str(DEVICE),

        "classes":
            CLASS_NAMES

    }


# ============================================================
# PREDICT
# ============================================================

@app.post(
    "/predict"
)
async def predict(
    file: UploadFile = File(...)
):

    try:

        # ----------------------------------------------------
        # CHECK FILE
        # ----------------------------------------------------

        if not file.filename:

            return JSONResponse(

                status_code=400,

                content={

                    "success":
                        False,

                    "error":
                        "Nama file kosong"

                }
            )


        # ----------------------------------------------------
        # READ
        # ----------------------------------------------------

        contents = await file.read()


        if len(contents) == 0:

            return JSONResponse(

                status_code=400,

                content={

                    "success":
                        False,

                    "error":
                        "File kosong"

                }
            )


        # ----------------------------------------------------
        # OPEN IMAGE
        # ----------------------------------------------------

        image = Image.open(
            BytesIO(contents)
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        result = predict_image(
            image
        )


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return {

            "success":
                True,

            "filename":
                file.filename,

            "grade":
                result["grade"],

            "confidence":
                result["confidence"],

            "probabilities":
                result["probabilities"]

        }


    except Exception as e:

        return JSONResponse(

            status_code=400,

            content={

                "success":
                    False,

                "error":
                    str(e)

            }
        )


# ============================================================
# TEST JSON
# ============================================================

@app.get("/info")
def info():

    return {

        "project":
            "SIAM Bali",

        "purpose":
            "Klasifikasi grade buah",

        "model":
            "MobileNetV2",

        "version":
            "V3",

        "classes":
            CLASS_NAMES,

        "input":
            "image",

        "output":
            "A / B / C"

    }