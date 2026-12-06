import base64

from fastapi import FastAPI, File, UploadFile, HTTPException
import io
import uvicorn
from PIL import  Image
import torch
import torch
import torch.nn as nn
import torch.optim as optim
import zipfile
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split

app = FastAPI()

class Imaged(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 16 * 16, 128),
        nn.ReLU(),
        nn.Linear(128, 4)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Imaged()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)

transforms_data = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

classes = ['circle', 'square', 'star', 'triangle']

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    try:
        d = await file.read()
        if not d:
         raise HTTPException(status_code=400, detail='no image')
        img = Image.open(io.BytesIO(d)).convert('RGB')
        img_t = transforms_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_t)
            pred = y_pred.argmax(dim=1).item()
        return {
            'A':  classes[pred]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8001)


