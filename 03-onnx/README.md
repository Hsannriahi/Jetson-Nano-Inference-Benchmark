# 03 · Export VGG16 to ONNX

On the export workstation, place `vgg16_cifar10.pth` in the repository root and run the [exporter](../05-benchmark/export_onnx.py) from there.

~~~bash
python3 -m pip install -r requirements-export.txt
python3 05-benchmark/export_onnx.py
~~~

The exporter writes `vgg16_cifar10.onnx` using opset 11. One FP32 input of shape 1 × 3 × 224 × 224 produces ten class scores. The exporter compares those scores with PyTorch on one deterministic input. This check covers a single example.

Copy the ONNX file to the repository root on the Jetson Nano. With ONNX Runtime installed, run the CPU provider on the same image used for PyTorch.

~~~bash
python3 05-benchmark/benchmark.py onnx image.png
~~~

[pt2omx.py](pt2omx.py) and [main_omx.py](main_omx.py) preserve the earlier experiment with `model_cifar10.onnx`. The shared benchmark keeps preprocessing consistent across backends.

[Project overview](../README.md) · [Next step](../04-tensorrt/README.md)
