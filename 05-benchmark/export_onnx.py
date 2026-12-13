"""Export a fixed batch of one image and check CPU numerical agreement."""
import argparse
import inspect
import numpy as np
import onnx
import onnxruntime as ort
import torch
from model import load_model, SHAPE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="vgg16_cifar10.pth")
    parser.add_argument("--output", default="vgg16_cifar10.onnx")
    args = parser.parse_args()
    model = load_model(args.weights)
    torch.manual_seed(42)
    sample = torch.rand(SHAPE) * 2 - 1
    options = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        options["dynamo"] = False
    with torch.no_grad():
        reference = model(sample).numpy()
        torch.onnx.export(model, sample, args.output, opset_version=11,
                          input_names=["input"], output_names=["logits"], **options)
    onnx.checker.check_model(args.output)
    session = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    result = session.run(None, {"input": sample.numpy()})[0]
    np.testing.assert_allclose(reference, result, rtol=1e-3, atol=1e-4)
    print("ONNX verified. Max absolute logit difference:", np.max(abs(reference - result)))


if __name__ == "__main__":
    main()
