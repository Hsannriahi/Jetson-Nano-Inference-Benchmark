from torchvision import models
import onnx
import onnxruntime as ort

# Étape 1 : Charger le modèle PyTorch
model_path = "model_cifar10.pt"  # Remplacez par le chemin vers votre modèle
model = torch.load(model_path, map_location=torch.device('cpu'))
model.eval()  # Mettre le modèle en mode évaluation
print("Modèle chargé avec succès.")

# Étape 2 : Définir une entrée fictive pour l'exportation
dummy_input = torch.randn(1, 3, 224, 224)  # Adaptez la taille à votre modèle

# Étape 3 : Exporter le modèle en ONNX
onnx_model_path = "model_cifar10.onnx"
torch.onnx.export(
    model,
    dummy_input,
    onnx_model_path,
    export_params=True,
    opset_version=11,  # Version d'ONNX
    do_constant_folding=True,  # Optimisations
    input_names=['input'],  # Nom des entrées
    output_names=['output'],  # Nom des sorties
    dynamic_axes=None  # Entrées de taille fixe
)
print(f"Modèle exporté au format ONNX : {onnx_model_path}")

# Étape 4 : Vérifier l'intégrité du modèle ONNX
onnx_model = onnx.load(onnx_model_path)
onnx.checker.check_model(onnx_model)
print("Modèle ONNX vérifié avec succès.")

# Étape 5 : Inférence avec ONNX Runtime
ort_session = ort.InferenceSession(onnx_model_path)

# Préparer l'entrée pour ONNX Runtime
onnx_inputs = {"input": dummy_input.numpy()}

# Effectuer une inférence
onnx_outputs = ort_session.run(None, onnx_inputs)
print("Résultat d'inférence ONNX :", onnx_outputs)
