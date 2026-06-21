from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io, torch
from torchvision import transforms

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load model (placeholder)
model = torch.load("model/crop_model.pth", map_location="cpu")
model.eval()

labels = ["Healthy", "Bacterial Blight", "Leaf Spot", "Pest Attack", "Yellow Rust", "Nutrient Deficiency"]

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
    ])
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.softmax(output, dim=1)
        conf, pred_idx = torch.max(prob, 1)
    return {
        "disease": labels[pred_idx.item()],
        "confidence": float(conf.item())
    }
