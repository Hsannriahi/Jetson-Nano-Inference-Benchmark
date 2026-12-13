import onnxruntime as ort
import numpy as np
from PIL import Image
import argparse
import torch
import torchvision.transforms as transforms
import time  # Importation de la bibliothèque time pour mesurer le temps d'exécution

# Liste des labels pour CIFAR-10
class_labels = [
    "Avion", "Automobile", "Oiseau", "Chat", "Cerf",
    "Chien", "Grenouille", "Cheval", "Bateau", "Camion"
]

# Fonction pour prétraiter l'image
def preprocess_image(image_path):
    # Charger l'image
    image = Image.open(image_path).convert('RGB')

    # Définir les transformations nécessaires (redimensionnement, normalisation)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),  # Redimensionner l'image à 224x224
        transforms.ToTensor(),  # Convertir l'image en tensor
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normaliser selon ImageNet
    ])

    # Appliquer les transformations
    image_tensor = preprocess(image).unsqueeze(0)  # Ajouter une dimension batch
    return image_tensor

# Fonction pour faire des prédictions avec le modèle ONNX
def predict(model_path, image_tensor):
    # Charger le modèle ONNX
    ort_session = ort.InferenceSession(model_path)

    # Préparer l'entrée (convertir en numpy array)
    input_name = ort_session.get_inputs()[0].name
    image_input = image_tensor.numpy()

    # Faire l'inférence
    outputs = ort_session.run(None, {input_name: image_input})

    # Sortie du modèle : un vecteur avec les probabilités des classes
    return outputs[0]

# Fonction principale
def main():
    # Argument du terminal pour le chemin de l'image
    parser = argparse.ArgumentParser(description='Test a CIFAR-10 model in ONNX format.')
    parser.add_argument('image_path', type=str, help='Path to the image for prediction')
    args = parser.parse_args()

    # Prétraiter l'image
    image_tensor = preprocess_image(args.image_path)

    # Chemin du modèle ONNX
    model_path = 'model_cifar10.onnx'

    # Mesurer le temps d'exécution de l'inférence
    start_time = time.time()  # Temps avant l'inférence

    # Faire la prédiction
    predictions = predict(model_path, image_tensor)

    # Temps après l'inférence
    end_time = time.time()

    # Trouver la classe prédite (indice avec la probabilité la plus élevée)
    predicted_class_index = np.argmax(predictions)
    predicted_class_name = class_labels[predicted_class_index]  # Nom de la classe correspondante
    predicted_probability = predictions[0][predicted_class_index]

    # Calcul du temps d'exécution
    inference_time = end_time - start_time

    # Afficher la classe prédite, la probabilité et le temps d'inférence
    print(f'Classe prédite : {predicted_class_name} avec une probabilité de {predicted_probability:.4f}')
    print(f"Temps d'inférence : {inference_time:.6f} secondes")

if __name__ == '__main__':
    main()

