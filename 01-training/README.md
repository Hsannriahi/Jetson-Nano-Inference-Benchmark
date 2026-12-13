# 01 · Train VGG16 on CIFAR-10

Open [train_vgg16.ipynb](train_vgg16.ipynb) in Google Colab, select a GPU runtime and run all cells. The notebook adapts an ImageNet-pretrained VGG16 to the ten CIFAR-10 classes. It resizes RGB images to 224 × 224 and normalizes each channel with mean 0.5 and standard deviation 0.5.

Download the weights as `vgg16_cifar10.pth` and place them in the repository root. Both the PyTorch benchmark and ONNX exporter use these weights.

## Academic experiment

[colab_experiment.ipynb](colab_experiment.ipynb) preserves the five-epoch run. It saves the complete model as `model_cifar10.pt` for the standalone scripts. The two checkpoint formats are different. Renaming a file does not convert it.

![Recorded training accuracy](training-accuracy.png)

[Project overview](../README.md) · [Next step](../02-pytorch-inference/README.md)
