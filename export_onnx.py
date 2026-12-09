"""Converts models/alexnet_plants.pt for the website, so phones can identify plants in the browser.

    python export_onnx.py                 # export, shrink, check against PyTorch, split
    python export_onnx.py --check 2000    # check on more validation photos

Writes docs/plant_model.json (class list and part names) and docs/plant_model_1.bin, _2.bin, ...
The fully connected layers are stored as 8-bit integers (about 55 MB instead of 218 MB); the conv
layers stay float32. Parts are under 24 MB each because GitHub's web uploader takes 25 MB at most.
Needs: pip install onnx onnxruntime onnxscript
"""
import argparse
import json
import os
import random
import tempfile

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

import config
from model import IMAGENET_MEAN, IMAGENET_STD, PlantClassifier, eval_tf
from train import photo_groups, split_indices

PART_BYTES = 24 * 1000 * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=1000, help="validation photos to compare with PyTorch")
    args = ap.parse_args()
    cfg = config.load()
    species = config.load_species(cfg)
    clf = PlantClassifier(config.path(cfg["model"]["weights_path"]))
    net, classes = clf.net, clf.classes

    tmp = tempfile.mkdtemp()
    full, small = os.path.join(tmp, "full.onnx"), os.path.join(tmp, "int8.onnx")
    torch.onnx.export(net, torch.zeros(1, 3, 224, 224), full, input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    quantize_dynamic(full, small, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
    print(f"ONNX float32 {os.path.getsize(full) / 1e6:.1f} MB, int8 {os.path.getsize(small) / 1e6:.1f} MB")
    sess = ort.InferenceSession(small, providers=["CPUExecutionProvider"])

    # Same grouped validation split as train.py, so these are photos the model didn't train on.
    from torchvision import datasets
    ds = datasets.ImageFolder(config.path("data/images"))
    _, val_idx = split_indices(ds.targets, photo_groups(ds.samples), 0.2)
    random.Random(0).shuffle(val_idx)
    status = lambda c: species[c]["status"] if c in species else "other"
    agree = pt_ok = ox_ok = pt_group = ox_group = 0
    checked = val_idx[:args.check]
    for n, i in enumerate(checked, 1):
        path, target = ds.samples[i]
        x = eval_tf(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p = int(net(x).argmax(1))
        o = int(sess.run(None, {"image": x.numpy()})[0].argmax(1)[0])
        agree += p == o
        pt_ok += p == target
        ox_ok += o == target
        pt_group += status(classes[p]) == status(classes[target])
        ox_group += status(classes[o]) == status(classes[target])
        if n % 250 == 0:
            print(f"  checked {n}/{len(checked)}", flush=True)
    k = len(checked)
    print(f"Top-1 agreement with PyTorch: {agree / k:.1%} on {k} validation photos")
    print(f"Species accuracy:     PyTorch {pt_ok / k:.1%}, int8 ONNX {ox_ok / k:.1%}")
    print(f"Native vs. invasive:  PyTorch {pt_group / k:.1%}, int8 ONNX {ox_group / k:.1%}")
    for img in ["plant.jpg", "plant2.jpg", "plant3.png"]:
        if os.path.exists(img):
            x = eval_tf(Image.open(img).convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                pp = torch.softmax(net(x), 1)[0]
            op = sess.run(None, {"image": x.numpy()})[0][0]
            op = np.exp(op - op.max()); op /= op.sum()
            print(f"  {img}: PyTorch {classes[int(pp.argmax())]} {float(pp.max()):.0%}, "
                  f"int8 ONNX {classes[int(op.argmax())]} {float(op.max()):.0%}")

    docs = config.path("docs")
    data = open(small, "rb").read()
    parts = []
    for n, start in enumerate(range(0, len(data), PART_BYTES), 1):
        name = f"plant_model_{n}.bin"
        with open(os.path.join(docs, name), "wb") as f:
            f.write(data[start:start + PART_BYTES])
        parts.append(name)
    trained = json.load(open(config.path("models/results.json"), encoding="utf-8")).get("trained")
    manifest = {"trained": trained, "bytes": len(data), "parts": parts, "classes": classes,
                "input": "image", "output": "logits", "size": 224, "resize": 256,
                "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                "min_confidence": cfg["model"]["min_confidence"], "top_k": cfg["model"]["top_k"]}
    with open(os.path.join(docs, "plant_model.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote docs/plant_model.json and {len(parts)} parts ({len(data) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
