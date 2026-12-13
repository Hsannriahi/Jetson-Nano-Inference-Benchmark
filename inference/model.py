"""Common CIFAR-10 model and input contract."""
import inspect
import torch
from PIL import Image
from torchvision import models, transforms

CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SHAPE = (1, 3, 224, 224)


def load_model(path):
    # Use only your own state dictionaries, especially on older Jetson builds.
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    state = torch.load(path, **options)
    model = models.vgg16(num_classes=10)
    model.load_state_dict(state)
    return model.eval()


def preprocess(path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    with Image.open(path) as image:
        return transform(image.convert("RGB")).unsqueeze(0).contiguous()
