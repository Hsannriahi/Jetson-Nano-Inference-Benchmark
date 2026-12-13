# 05 · Compare four inference backends

The academic project ran all four implementations on Jetson Nano. This shared runner provides a common timing procedure for repeat measurements.

Use JetPack-compatible versions of PyTorch, torchvision, Pillow, NumPy, ONNX Runtime and TensorRT. Place the test image and the three files from stages 01, 03 and 04 in the repository root. Use the same trained weights throughout.

| Backend | File |
| --- | --- |
| PyTorch CPU and CUDA | `vgg16_cifar10.pth` |
| ONNX Runtime CPU | `vgg16_cifar10.onnx` |
| TensorRT | `vgg16_cifar10.engine` |

Run from the repository root.

~~~bash
for backend in cpu cuda onnx tensorrt; do
  python3 05-benchmark/benchmark.py "$backend" image.png --warmup 5 --runs 30
done
~~~

Compare the predicted classes first. Measuring accuracy requires a labeled dataset. For latency, record the mean, median and 95th percentile in milliseconds. The runner excludes loading and preprocessing and synchronizes GPU work. Keep power mode and clocks consistent and record device temperature and software versions.

The single-call timings and engine measurements in the academic report used different procedures. Keep those results separate from repeat measurements.

[Project overview](../README.md)
