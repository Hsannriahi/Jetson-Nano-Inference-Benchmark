import torch
import time
import sys
import warnings
import numpy as np
import tensorrt as trt
from PIL import Image
from torchvision import transforms

warnings.filterwarnings("ignore")

# Définition des classes (exemple pour CIFAR-10)
class_labels = [
    "Avion", "Automobile", "Oiseau", "Chat", "Cerf",
    "Chien", "Grenouille", "Cheval", "Bateau", "Camion"
]

# Fonction de chargement du modèle TensorRT (.engine)
def load_engine(engine_path):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        engine_data = f.read()
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(engine_data)
    return engine

# Charger le modèle .engine
engine_path = 'model_cifar10.engine'
engine = load_engine(engine_path)
context = engine.create_execution_context()

# Fonction de prétraitement et prédiction
def predict_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Charger et prétraiter l'image
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).numpy()

    # Conversion de l'image pour TensorRT
    input_data = np.ascontiguousarray(image)  # TensorRT attend des données contiguës
    input_data = input_data.astype(np.float32)

    # Créer un buffer pour l'entrée et la sortie
    bindings = [input_data.ctypes.data]
    output_data = np.empty((1, 10), dtype=np.float32)  # 10 classes pour CIFAR-10

    # Lancer l'inférence
    start_time = time.time()
    context.execute_v2(bindings=bindings + [output_data.ctypes.data])
    inference_time = time.time() - start_time  # Temps en secondes
    print(f"Temps d'inférence : {inference_time:.6f} secondes")

    # Retourner la classe prédite
    predicted_class = np.argmax(output_data)
    return class_labels[predicted_class]

# Lancer la prédiction depuis le chemin fourni en argument
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Utilisation : python3 main.py /chemin/vers/image")
        sys.exit(1)

    image_path = sys.argv[1]
    try:
        predicted_class = predict_image(image_path)
        print(f"La classe prédite est : {predicted_class}")
    except Exception as e:
        print(f"Erreur lors de la prédiction : {e}")
