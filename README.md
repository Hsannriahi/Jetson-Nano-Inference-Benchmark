# VGG16 inference on NVIDIA Jetson Nano

![Jetson Nano](https://img.shields.io/badge/NVIDIA-Jetson_Nano-52782c) ![PyTorch](https://img.shields.io/badge/PyTorch-VGG16-b64028) ![ONNX](https://img.shields.io/badge/ONNX-opset_11-255580) ![TensorRT](https://img.shields.io/badge/TensorRT-FP32-32655d)

We fine-tuned an ImageNet-pretrained VGG16 on CIFAR-10 in Google Colab. We implemented and ran four inference pipelines on an NVIDIA Jetson Nano using PyTorch on CPU, PyTorch with CUDA, ONNX Runtime and TensorRT. This was an Edge AI team project at the **École Nationale d’Ingénieurs de Tunis (ENIT), 2024–2025**.

## Deployment architecture

We used the CPU as a reference and moved the PyTorch model and its input to the GPU for CUDA inference. Both paths use the same trained weights. Exporting the model to ONNX opens two more paths. ONNX Runtime can run the graph directly, while TensorRT builds an engine for the Jetson GPU.

```mermaid
flowchart TD
    A["ImageNet-pretrained VGG16"] -->|Fine-tune on CIFAR-10| B["Trained PyTorch model"]
    B --> C["PyTorch CPU"]
    B --> D["PyTorch CUDA"]
    B -->|Export| E["ONNX graph"]
    E --> F["ONNX Runtime on CPU"]
    E -->|Build with trtexec| G["TensorRT engine"]
    G --> H["TensorRT on GPU"]
    C --> I["Compare inference latency"]
    D --> I
    F --> I
    H --> I
```

| Stage | What to look for |
| --- | --- |
| [01 · Training](01-training/) | Adapt the classifier to ten classes and save the weights. |
| [02 · PyTorch](02-pytorch-inference/) | Run the same network on CPU and CUDA. |
| [03 · ONNX](03-onnx/) | Export the graph and check its outputs against PyTorch. |
| [04 · TensorRT](04-tensorrt/) | Build and measure an engine on the Nano. |
| [05 · Benchmark](05-benchmark/) | Compare all four paths using one image and one timing procedure. |

## Training

The final layer maps 4,096 features to ten classes. All layers were fine-tuned for five epochs using SGD, a batch size of 40, a learning rate of 0.001, momentum of 0.9 and weight decay of 0.0005.

![Recorded training accuracy rising from 84.29% to 97.67% over five epochs](01-training/training-accuracy.png)

The [original notebook](01-training/colab_experiment.ipynb) recorded **97.67% training accuracy** and **93.19% test accuracy**. The test pass disabled gradients but left dropout active. The [updated notebook](01-training/train_vgg16.ipynb) calls model.eval() before testing and saves a state dictionary. Its results can differ.

## Recorded Jetson measurements

| Execution path | Recorded time | Measurement context |
| --- | ---: | --- |
| PyTorch CPU | 2.161 s | One call on a truck image |
| PyTorch CUDA | 27.441 s | One call without explicit CUDA synchronization |
| ONNX Runtime | — | No verified timing in the project report |
| TensorRT | 141.908 ms | Mean latency in the trtexec performance summary |

The TensorRT run reported **7.046 requests/s** and **141.846 ms** mean GPU compute time. These observations use different timing boundaries and cannot establish a speedup ratio. The report does not include a full post-conversion accuracy evaluation.

## Comparable runs

The [benchmark](05-benchmark/benchmark.py) resizes one RGB image to 224 × 224, scales each channel with mean and standard deviation 0.5, and uses the same class order for all four paths. It excludes loading and preprocessing, warms up five times, synchronizes CUDA and reports mean, median and p95 over 30 calls. GPU tensors are already on the device when timing begins. ONNX Runtime uses its CPU provider.

1. Run [train_vgg16.ipynb](01-training/train_vgg16.ipynb) in Colab with PyTorch, torchvision and Matplotlib. Download vgg16_cifar10.pth to the repository root. The trained checkpoint, ONNX graph and engine are not bundled.
2. On a development machine, install the [export dependencies](requirements-export.txt). Export a static FP32 graph and compare the ten output logits on one deterministic input.

```bash
python3 -m pip install -r requirements-export.txt
python3 05-benchmark/export_onnx.py
```

3. Transfer the graph, weights and repository to the Nano. Use PyTorch and torchvision builds compatible with its JetPack installation, plus NumPy, Pillow and ONNX Runtime. Build the engine on the Nano using the JetPack TensorRT tools. The example uses the TensorRT 8 binding API and a 1,024 MiB workspace.

```bash
/usr/src/tensorrt/bin/trtexec --onnx=vgg16_cifar10.onnx --saveEngine=vgg16_cifar10.engine --workspace=1024
/usr/src/tensorrt/bin/trtexec --loadEngine=vgg16_cifar10.engine
```

4. From the repository root, replace image.png with the same local image for every run. Use the same power mode and record temperature, clock settings and runtime versions.

```bash
python3 05-benchmark/benchmark.py cpu image.png
python3 05-benchmark/benchmark.py cuda image.png
python3 05-benchmark/benchmark.py onnx image.png
python3 05-benchmark/benchmark.py tensorrt image.png
```

Use the scripts in stages 02–04 to follow the initial experiments. For new measurements, use the commands above. Only load trusted checkpoints and engines.
