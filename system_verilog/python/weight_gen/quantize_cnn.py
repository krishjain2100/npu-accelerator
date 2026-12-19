#!/usr/bin/env python3
"""Convert the FP32 LeNet-5 and DS-CNN-S checkpoints to INT8 after training.

Both accelerators rescale only by a rounded right shift, so every scale is a power of two:
a stored weight is round(w * 2**m) and a stored activation is round(a * 2**n), with one m
and one n per layer. The layer's shift is then m + n_input - n_output.

  activations  n is the power of two with the smallest squared error (rounding plus clipping
               to 0..127) on training inputs only
  weights      m is the power of two with the smallest squared error (clipping to -128..127)
               on the layer's weights, after folding batch normalization into them

Run this after retraining; it measures the activation scales and records them in
checkpoints/training.json. install_weights.py then converts and exports without needing
the training data.

  python quantize_cnn.py --mnist DIR --speech-features features.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import train_audio_weights as audio
import train_lenet as lenet

REPO = Path(__file__).resolve().parents[3]
CKPT = REPO / "checkpoints"
RECORD = CKPT / "training.json"
LENET_LAYERS = ("c1", "c2", "c3", "fc1", "fc2")
LENET_IMAGES = 5000   # the first training images
AUDIO_CLIPS = 2000    # spread evenly over the training split
# LeNet sees pixels 0..15, which are 15 times the float input; c1 absorbs the factor.
LENET_INPUT = 15


def best_exponent(values, low, high, exponents=range(-12, 16)):
    """The e that minimizes the squared error of storing VALUES as clipped round(v * 2**e)."""
    values = values.double()
    errors = {e: float(((values * 2.0 ** e).round().clamp(low, high) / 2.0 ** e - values).square().mean())
              for e in exponents}
    return min(errors, key=errors.get)


def lenet_float_layers(model):
    layers = []
    for name in LENET_LAYERS:
        layer = getattr(model, name)
        scale = 1 / LENET_INPUT if name == "c1" else 1
        layers.append((layer.weight.detach().double() * scale, layer.bias.detach().double()))
    return layers


def audio_float_layers(model):
    """Convolutions with batch normalization folded in, then the classifier."""
    layers = []
    for conv, norm in zip(model.convs, model.norms):
        gain = norm.weight.detach().double() / torch.sqrt(norm.running_var.double() + norm.eps)
        bias = (conv.bias.detach().double() - norm.running_mean.double()) * gain + norm.bias.detach().double()
        layers.append((conv.weight.detach().double() * gain[:, None, None, None], bias))
    layers.append((model.classifier.weight.detach().double(), model.classifier.bias.detach().double()))
    return layers


@torch.no_grad()
def calibrate(model, inputs, activations):
    """Activation exponents n, one per hidden layer, from the FP32 outputs after ReLU."""
    seen = [[] for _ in activations]
    hooks = [module.register_forward_hook(lambda _m, _i, out, store=store: store.append(F.relu(out).flatten()))
             for module, store in zip(activations, seen)]
    for batch in inputs.split(500):
        model(batch)
    for hook in hooks:
        hook.remove()
    return [best_exponent(torch.cat(store), 0, 127) for store in seen]


def convert(layers, exponents):
    """Float layers and activation exponents -> integer (weights, biases) and the shifts."""
    result, shifts, n_in = [], [], 0
    for i, (weight, bias) in enumerate(layers):
        m = best_exponent(weight, -128, 127)
        if i < len(exponents):
            m = max(m, exponents[i] - n_in)  # the hardware cannot shift left
            shifts.append(m + n_in - exponents[i])
        w = (weight * 2.0 ** m).round().clamp(-128, 127).to(torch.int32).numpy()
        b = (bias * 2.0 ** (m + n_in)).round().to(torch.int64)
        if int(b.abs().max()) >= 1 << 31:
            raise ValueError(f"layer {i}: bias does not fit in 32 bits")
        result.append((w, b.to(torch.int32).numpy()))
        if i < len(exponents):
            n_in = exponents[i]
    return result, shifts


def load(model, name):
    model.load_state_dict(torch.load(CKPT / name, map_location="cpu", weights_only=True))
    return model.eval()


def recorded(name):
    return json.loads(RECORD.read_text())["models"][name]["activation_exponents"]


def quantize_lenet(exponents=None):
    """{layer: (weights, biases)} and the shifts of Conv1, Conv2, Conv3 and FC1."""
    layers = lenet_float_layers(load(lenet.LeNet(), "lenet_float.pt"))
    result, shifts = convert(layers, exponents or recorded("lenet"))
    return dict(zip(LENET_LAYERS, result)), shifts


def quantize_audio(exponents=None):
    """The arrays stored in weights.npz: w0..w8, b0..b8, wf, bf and shifts."""
    layers = audio_float_layers(load(audio.DSCNNS(), "dscnn_s.pt"))
    result, shifts = convert(layers, exponents or recorded("audio"))
    arrays = {}
    for name, (w, b) in zip([*map(str, range(9)), "f"], result):
        arrays[f"w{name}"], arrays[f"b{name}"] = w.astype(np.int8), b
    arrays["shifts"] = np.asarray(shifts, np.int32)
    return arrays


def pack(values, bits):
    word = sum((int(value) & ((1 << bits)-1)) << (i*bits) for i, value in enumerate(values))
    return f"{word:0{len(values)*bits//4}x}"


def export_layer(weights_and_biases, name: str, p: int, kpar: int, outdir: Path):
    """Write one LeNet layer's ROMs, packed for P lanes and KPAR terms per cycle."""
    w, b = weights_and_biases
    out_c = w.shape[0]
    groups = (out_c+p-1)//p
    lanes = (out_c+groups-1)//groups
    if w.ndim == 4:
        _, in_c, kernel, _ = w.shape
        flat = w.transpose(2, 3, 1, 0).reshape(kernel*kernel*in_c, out_c)
        terms_per_kernel_row = kernel*in_c
        chunks = (terms_per_kernel_row+kpar-1)//kpar
        rows = []
        for group in range(groups):
            for ky in range(kernel):
                for chunk in range(chunks):
                    values = []
                    for t in range(kpar):
                        term = chunk*kpar+t
                        for lane in range(lanes):
                            oc = group*lanes+lane
                            values.append(int(flat[ky*terms_per_kernel_row+term, oc])
                                          if term<terms_per_kernel_row and oc<out_c else 0)
                    rows.append(pack(values, 8))
    else:
        in_dim = w.shape[1]
        rows = []
        for group in range(groups):
            for term in range(in_dim):
                rows.append(pack([int(w[group*lanes+lane,term])
                                  if group*lanes+lane<out_c else 0
                                  for lane in range(lanes)], 8))
    bias_rows = [pack([int(b[group*lanes+lane]) if group*lanes+lane<out_c else 0
                       for lane in range(lanes)], 32) for group in range(groups)]
    (outdir / f"tb_{name}_weights.hex").write_text("\n".join(rows)+"\n")
    (outdir / f"tb_{name}_bias.hex").write_text("\n".join(bias_rows)+"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mnist", type=Path, help="folder with the MNIST training files; calibrates LeNet-5")
    ap.add_argument("--speech-features", type=Path,
                    help="features.npz written by train_audio_weights.py; calibrates DS-CNN-S")
    args = ap.parse_args()
    if not (args.mnist or args.speech_features):
        ap.error("give --mnist, --speech-features or both")
    record = json.loads(RECORD.read_text())
    if args.mnist:
        model = load(lenet.LeNet(), "lenet_float.pt")
        images = lenet.dataset(args.mnist, True, False).tensors[0][:LENET_IMAGES]
        exponents = calibrate(model, images, [model.c1, model.c2, model.c3, model.fc1])
        record["models"]["lenet"]["activation_exponents"] = exponents
        print("LeNet-5  activation exponents", exponents, "shifts", quantize_lenet(exponents)[1])
    if args.speech_features:
        with np.load(args.speech_features) as z:
            clips = z["x"][z["split"] == 0]
        clips = clips[np.linspace(0, len(clips) - 1, AUDIO_CLIPS).astype(int)]
        model = load(audio.DSCNNS(), "dscnn_s.pt")
        exponents = calibrate(model, torch.from_numpy(clips), list(model.norms))
        record["models"]["audio"]["activation_exponents"] = exponents
        print("DS-CNN-S activation exponents", exponents, "shifts", quantize_audio(exponents)["shifts"].tolist())
    RECORD.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
