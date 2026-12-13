# 04 · Build a TensorRT engine on Jetson Nano

Build the engine on the target board using its JetPack installation. With TensorRT 8 and `vgg16_cifar10.onnx` in the repository root, run these commands from that directory.

~~~bash
/usr/src/tensorrt/bin/trtexec --onnx=vgg16_cifar10.onnx --saveEngine=vgg16_cifar10.engine --workspace=1024
/usr/src/tensorrt/bin/trtexec --loadEngine=vgg16_cifar10.engine
~~~

The first command compiles the ONNX graph for the GPU. The second measures engine performance. To check a prediction, pass the same image used in the other three runs through the shared benchmark.

~~~bash
python3 05-benchmark/benchmark.py tensorrt image.png
~~~

[main_engine.py](main_engine.py) preserves the academic implementation. The recorded engine timing alone cannot establish classification accuracy.

[Project overview](../README.md) · [Next step](../05-benchmark/README.md)
