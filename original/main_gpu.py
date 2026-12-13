import torch
import torchvision.transforms as transforms
from PIL import Image
import sys

# Vérifier si un argument a été passé
if len(sys.argv) != 2:
    print("Usage: python3 main_gpu.py <chemin_image>")
    sys.exit(1)

# Récupérer le chemin de l'image depuis la ligne de commande
image_path = sys.argv[1]

# Vérifier la disponibilité du GPU
if not torch.cuda.is_available():
    print("Erreur : Aucun GPU disponible. Assurez-vous que votre machine dispose d'un GPU et que CUDA est configuré.")
    sys.exit(1)

# Définir le chemin du modèle
model_path = "model_cifar10.pt"
device = torch.device("cuda:0")  # Forcer l'utilisation du GPU
print(f"Code exécuter sur : cuda")

# Charger le modèle sur le GPU
model = torch.load(model_path, map_location=device)
model.eval()  # Passer en mode évaluation

# Définir les classes
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# Prétraitement de l'image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def predict_image(image_path):
    # Charger l'image
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Erreur lors du chargement de l'image : {e}")
        sys.exit(1)

    image = transform(image).unsqueeze(0).to(device)

    # Temps d'inférence
    import time
    start_time = time.time()
    outputs = model(image)
    inference_time = time.time() - start_time

    # Prédiction
    _, predicted = torch.max(outputs, 1)
    print(f"Classe prédite : {classes[predicted.item()]}")
    print(f"Temps d'inférence : {inference_time:.6f} secondes")

if __name__ == "__main__":
    predict_image(image_path)
