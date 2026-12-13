# VGG16 inference on NVIDIA Jetson Nano

![Jetson Nano](https://img.shields.io/badge/NVIDIA-Jetson_Nano-52782c) ![PyTorch](https://img.shields.io/badge/PyTorch-VGG16-b64028) ![ONNX](https://img.shields.io/badge/ONNX-opset_11-255580) ![TensorRT](https://img.shields.io/badge/TensorRT-FP32-32655d)

We fine-tuned an ImageNet-pretrained VGG16 on CIFAR-10 in Google Colab and explored four ways to classify images on an NVIDIA Jetson Nano. This was an Edge AI team project at the **École Nationale d’Ingénieurs de Tunis (ENIT), 2024–2025**.

## Training

The final layer maps 4,096 features to ten classes. All layers were fine-tuned for five epochs using SGD, a batch size of 40, a learning rate of 0.001, momentum of 0.9 and weight decay of 0.0005.

![Recorded training accuracy rising from 84.29% to 97.67% over five epochs](training/training-accuracy.png)

The [original notebook](original/colab_experiment.ipynb) recorded **97.67% training accuracy** and **93.19% test accuracy**. The test pass disabled gradients but left dropout active. The [updated notebook](training/train_vgg16.ipynb) calls model.eval() before testing and saves a state dictionary. Its results can differ.

## Recorded Jetson measurements

| Execution path | Recorded time | Measurement context |
| --- | ---: | --- |
| PyTorch CPU | 2.161 s | One call on a truck image |
| PyTorch CUDA | 27.441 s | One call without explicit CUDA synchronization |
| ONNX Runtime | — | No verified timing in the project report |
| TensorRT | 141.908 ms | Mean latency in the trtexec performance summary |

The TensorRT run reported **7.046 requests/s** and **141.846 ms** mean GPU compute time. These observations use different timing boundaries and cannot establish a speedup ratio. The report does not include a full post-conversion accuracy evaluation.

## Comparable runs

The [benchmark](inference/benchmark.py) resizes one RGB image to 224 × 224, scales each channel with mean and standard deviation 0.5, and uses the same class order for all four paths. It excludes loading and preprocessing, warms up five times, synchronizes CUDA and reports mean, median and p95 over 30 calls. GPU tensors are already on the device when timing begins. ONNX Runtime uses its CPU provider.

1. Run [train_vgg16.ipynb](training/train_vgg16.ipynb) in Colab with PyTorch, torchvision and Matplotlib. Download vgg16_cifar10.pth to the repository root. The trained checkpoint, ONNX graph and engine are not bundled.
2. On a development machine, install the [export dependencies](requirements-export.txt). Export a static FP32 graph and compare the ten output logits on one deterministic input.

```bash
python3 -m pip install -r requirements-export.txt
python3 inference/export_onnx.py
```

3. Transfer the graph, weights and repository to the Nano. Use PyTorch and torchvision builds compatible with its JetPack installation, plus NumPy, Pillow and ONNX Runtime. Build the engine on the Nano using the JetPack TensorRT tools. The example uses the TensorRT 8 binding API and a 1,024 MiB workspace.

```bash
/usr/src/tensorrt/bin/trtexec --onnx=vgg16_cifar10.onnx --saveEngine=vgg16_cifar10.engine --workspace=1024
/usr/src/tensorrt/bin/trtexec --loadEngine=vgg16_cifar10.engine
```

4. From the repository root, replace image.png with the same local image for every run. Use the same power mode and record temperature, clock settings and runtime versions.

```bash
python3 inference/benchmark.py cpu image.png
python3 inference/benchmark.py cuda image.png
python3 inference/benchmark.py onnx image.png
python3 inference/benchmark.py tensorrt image.png
```

## Implementation notes

The [original scripts](original/) document the academic experiment. Use the updated commands above for new measurements. The original exporter omitted the torch import. The ONNX path used ImageNet normalization and timed session creation. The TensorRT script passed host pointers for a 32 × 32 image to a graph exported at 224 × 224. The new runner checks binding shapes and uses CUDA buffers. Only load trusted checkpoints and engines.

The updated CPU and ONNX code paths were checked with temporary VGG16 weights. The CUDA and TensorRT paths still need a run on Jetson hardware.
