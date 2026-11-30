
import numpy as np
import torch
import torch.nn as nn

from torchvision.models import swin_t, Swin_T_Weights
from torchvision import transforms


IMAGE_SIZE = 224
FEATURE_DIM = 768

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 1. Prepare the input image
transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BICUBIC
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 2. Load the pretrained network
def load_transformer():

    weights = Swin_T_Weights.IMAGENET1K_V1

    model = swin_t(weights=weights)

    # Remove the classification layer
    model.head = nn.Identity()

    # Freeze all network parameters
    for param in model.parameters():
        param.requires_grad = False

    # Set evaluation mode
    model.eval()

    model = model.to(DEVICE)

    return model


# 3. Extract features from one image
@torch.inference_mode()
def transformer_features(img, model):

    x = transform(img)

    x = x.unsqueeze(0)

    x = x.to(DEVICE)

    features = model(x)

    features = features.squeeze(0)

    return features.cpu().numpy().astype(np.float32)


# 4. Generate feature names
def transformer_names():

    return [
        f"swin_t_{i:03d}"
        for i in range(FEATURE_DIM)
    ]

