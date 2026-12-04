"""Portable recordings of supported sequential dense networks. All exports are JSON data."""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _torch_layers(model):
    import torch.nn as nn
    if type(model) is not nn.Sequential:
        raise ValueError("Expected torch.nn.Sequential; custom forward graphs require an adapter")
    layers, params = [], []
    for name, op in model.named_children():
        kind = type(op)
        if kind is nn.Flatten and not layers and op.start_dim == 1 and op.end_dim == -1:
            continue
        if kind is nn.Linear:
            w = op.weight.detach().cpu().double().T.tolist()
            b = op.bias.detach().cpu().double().tolist() if op.bias is not None else [0.] * op.out_features
            layers.append(dict(size=op.out_features, activation="linear"))
            params.append(dict(weights=w, bias=b))
            continue
        names = {nn.ReLU:"relu", nn.LeakyReLU:"leaky_relu", nn.Sigmoid:"sigmoid", nn.Softmax:"softmax", nn.Identity:"linear"}
        if kind not in names or not layers or layers[-1]["activation"] != "linear" or (kind is nn.Softmax and op.dim not in (-1, 1)):
            raise ValueError(f"Unsupported operation at {name}: {op}")
        layers[-1]["activation"] = names[kind]
        if kind is nn.LeakyReLU:
            layers[-1]["alpha"] = float(op.negative_slope)
    return layers, params


def _keras_layers(model):
    import keras
    if type(model) is not keras.Sequential:
        raise ValueError("Expected keras.Sequential")
    layers, params = [], []
    for op in model.layers:
        kind = type(op)
        if kind is keras.layers.InputLayer:
            continue
        if kind is keras.layers.Flatten and not layers and op.data_format == "channels_last":
            continue
        if kind is keras.layers.Dense:
            if getattr(op,"lora_enabled",False) or getattr(op,"quantization_mode",None):
                raise ValueError(f"Unsupported adapted or quantized layer: {op.name}")
            w, *bias = op.get_weights()
            act = keras.activations.serialize(op.activation)
            if act not in ("linear","relu","sigmoid","softmax"):
                raise ValueError(f"Unsupported activation at {op.name}: {act}")
            layers.append(dict(size=int(op.units), activation=act))
            params.append(dict(weights=w.tolist(), bias=bias[0].tolist() if bias else [0.] * op.units))
            continue
        if not layers or layers[-1]["activation"] != "linear":
            raise ValueError(f"Unsupported operation at {op.name}: {kind.__name__}")
        if kind is keras.layers.Activation:
            act = keras.activations.serialize(op.activation)
        elif kind is keras.layers.LeakyReLU:
            act = "leaky_relu"
            layers[-1]["alpha"] = float(op.negative_slope)
        elif kind is keras.layers.ReLU and op.max_value is None and op.threshold == 0 and op.negative_slope == 0:
            act = "relu"
        elif kind is keras.layers.Softmax and op.axis in (-1,1):
            act = "softmax"
        else:
            raise ValueError(f"Unsupported operation at {op.name}: {kind.__name__}")
        if act not in ("linear","relu","leaky_relu","sigmoid","softmax"):
            raise ValueError(f"Unsupported activation at {op.name}: {act}")
        layers[-1]["activation"] = act
    return layers, params


class Recorder:
    """Capture initialized parameters at epoch 0, then call capture after each epoch.

    loss is defined on the exported outputs. Choose the loss and per-output reduction
    used by your model. Supply normalized, flattened example vectors.
    """
    def __init__(self, name, *, framework, loss="mse", reduction=None, features=(), labels=(), examples=(), image=None):
        self.extract = {"keras":_keras_layers, "torch":_torch_layers}[framework]
        if loss not in ("mse","cross_entropy","binary_cross_entropy") or reduction not in (None,"sum","mean"):
            raise ValueError("Unsupported loss or reduction")
        self.run = dict(version=1, name=name, loss=loss, features=list(features), labels=list(labels), examples=list(examples), frames=[])
        if reduction:
            self.run["lossReduction"] = reduction
        if image:
            self.run["image"] = image

    def capture(self, model, epoch=0, *, loss=None, val_loss=None, accuracy=None):
        layers, params = self.extract(model)
        if not params:
            raise ValueError("At least one dense layer is required")
        shape = len(params[0]["weights"])
        frames = self.run["frames"]
        if frames and (self.run["layers"] != layers or shape != self.run["inputSize"] or epoch <= frames[-1]["epoch"]):
            raise ValueError("Architecture must match and epoch numbers must increase")
        self.run.update(layers=layers, inputSize=shape)
        frame = dict(epoch=int(epoch), params=params)
        for key,value in (("loss",loss),("valLoss",val_loss),("accuracy",accuracy)):
            if value is not None and math.isfinite(float(value)):
                frame[key] = float(value)
        frames.append(frame)
        return self

    def save(self, path):
        if not self.run["frames"]:
            raise ValueError("Capture model parameters first")
        path = Path(path)
        with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                json.dump(self.run,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            except BaseException:
                f.close()
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp,path)

    def keras_callback(self):
        import keras
        recorder = self
        class Capture(keras.callbacks.Callback):
            def on_train_begin(self, logs=None):
                recorder.capture(self.model)
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                recorder.capture(self.model, epoch+1, loss=logs.get("loss"), val_loss=logs.get("val_loss"), accuracy=logs.get("val_accuracy"))
        return Capture()

