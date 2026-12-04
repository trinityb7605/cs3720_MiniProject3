import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import BlipForConditionalGeneration, BlipProcessor

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load BLIP once when the server starts.
MODEL_ID = "Salesforce/blip-image-captioning-base"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading BLIP model...", flush=True)
processor = BlipProcessor.from_pretrained(MODEL_ID)
model = BlipForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
model.eval()
print(f"BLIP model ready on {device}.", flush=True)


@app.get("/")
def read_health():
    return {"message": "FastAPI BLIP captioning backend is running!"}


@app.post("/caption")
def caption_photo(file: UploadFile = File(...)):
    try:
        with Image.open(file.file, formats=["JPEG", "PNG"]) as image:
            # Correct the orientation recorded by the phone camera.
            photo = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=400, detail="Upload a valid JPEG or PNG image."
        ) from error

    inputs = processor(photo, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=40)

    caption = processor.decode(output_ids[0], skip_special_tokens=True)
    return {"caption": caption.strip()}
