"""Batch-one inference with the same RGB preprocessing for every backend."""
import argparse
from time import perf_counter
import numpy as np
import torch
from model import CLASSES, SHAPE, load_model, preprocess


def build_runner(backend, image, path):
    if backend == "onnx":
        import onnxruntime as ort
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        feed = {session.get_inputs()[0].name: image.numpy()}
        return lambda: session.run(None, feed)[0]

    device = "cpu" if backend == "cpu" else "cuda:0"
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this backend.")
    tensor = image.to(device)
    if backend != "tensorrt":
        model = load_model(path).to(device)
        return lambda: model(tensor)

    # JetPack TensorRT binding API. Keep the runtime and logger alive.
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(path, "rb") as stream:
        engine = runtime.deserialize_cuda_engine(stream.read())
    if engine is None or engine.num_bindings != 2:
        raise ValueError("Expected one input and one output. Rebuild on the target.")
    inp = engine.get_binding_index("input")
    out = engine.get_binding_index("logits")
    if min(inp, out) < 0 or not engine.binding_is_input(inp) or engine.binding_is_input(out):
        raise ValueError("Export using export_onnx.py first.")
    for index, shape in [(inp, SHAPE), (out, (1, 10))]:
        if tuple(engine.get_binding_shape(index)) != shape or engine.get_binding_dtype(index) != trt.float32:
            raise ValueError("Expected static FP32 input and output bindings.")
    context = engine.create_execution_context()
    output = torch.empty((1, 10), device=device, dtype=torch.float32)
    pointers = [0, 0]
    pointers[inp], pointers[out] = tensor.data_ptr(), output.data_ptr()

    def run(resources=(logger, runtime, engine, tensor)):
        if not context.execute_v2(pointers):
            raise RuntimeError("TensorRT execution failed.")
        return output

    return run


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cpu", "cuda", "onnx", "tensorrt"])
    parser.add_argument("image")
    parser.add_argument("--model")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("Use a nonnegative warmup and at least one measured run.")
    extension = {"onnx": "onnx", "tensorrt": "engine"}.get(args.backend, "pth")
    run = build_runner(args.backend, preprocess(args.image),
                       args.model or "vgg16_cifar10." + extension)
    gpu = args.backend in ("cuda", "tensorrt")
    if gpu:
        torch.cuda.synchronize()
    for _ in range(args.warmup):
        run()
    if gpu:
        torch.cuda.synchronize()
    times = []
    for _ in range(args.runs):
        start = perf_counter()
        scores = run()
        if gpu:
            torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    if torch.is_tensor(scores):
        scores = scores.cpu().numpy()
    if scores.shape != (1, 10) or not np.isfinite(scores).all():
        raise ValueError("Expected ten finite logits.")
    print(args.backend, CLASSES[int(scores.argmax())], "runs", args.runs)
    print("Latency (ms): mean {:.3f}, median {:.3f}, p95 {:.3f}".format(
        np.mean(times), np.median(times), np.percentile(times, 95)))


if __name__ == "__main__":
    main()
