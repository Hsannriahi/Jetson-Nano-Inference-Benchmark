# 02 · Run PyTorch on the CPU and GPU

CUDA runs the same PyTorch network on the Jetson GPU. Moving the model and input tensor to the GPU requires no file conversion.

With a CUDA-enabled PyTorch build for JetPack, place `vgg16_cifar10.pth` and a test image in the repository root. Run these commands there and compare the predicted classes.

~~~bash
python3 05-benchmark/benchmark.py cpu image.png
python3 05-benchmark/benchmark.py cuda image.png
~~~

## Standalone experiment

[main_cpu.py](main_cpu.py) and [main_gpu.py](main_gpu.py) load the full `model_cifar10.pt` checkpoint. Use only a trusted checkpoint with a compatible PyTorch version.

~~~bash
python3 02-pytorch-inference/main_cpu.py image.png
python3 02-pytorch-inference/main_gpu.py image.png
~~~

[Project overview](../README.md) · [Next step](../03-onnx/README.md)
