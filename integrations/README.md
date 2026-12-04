# NeuralCore recording toolkit

Open a recording with **Open model** in the Network Lab. Files stay in your browser. The notebook uses Java 17+ and Python 3. Select a labeled CSV and training settings in the notebook's configuration cell. Attach this toolkit ZIP as a Kaggle dataset alongside your CSV. The notebook also accepts a directory containing the extracted JAR.

## Existing NeuralCore saves

Run locally on a Java save you trust:

```sh
java -cp neuralcore.jar Save.RunWriter my-model.dat my-model.ncrun
```

The converter exports the final parameters. The inspector starts at checkpoint 0; an epoch history requires capture during training. Java applications can pass a Save.RunWriter as the last argument of either train overload in a try-with-resources block.

## PyTorch

Use a sequential chain of dense layers with optional initial flattening. The toolkit supports ReLU, LeakyReLU, sigmoid, softmax, and identity. Supply the loss on model outputs and the per-output reduction used for one sample. For classification models that output logits, append the corresponding probability activation in the export view for cross entropy. For binary cross entropy averaged over outputs use reduction="mean".

```python
from ncrun import Recorder
rec = Recorder("My classifier", framework="torch", loss="cross_entropy",
               features=["length","width"], labels=["A","B"],
               examples=[{"name":"Sample", "x":[0.2,0.7], "y":[1,0]}])
rec.capture(model, 0)
# At the end of each completed training epoch:
# rec.capture(model, epoch + 1, loss=train_loss, val_loss=validation_loss)
rec.save("model.ncrun")
```

## Keras

Build the Sequential model before capture. Use the same features, labels and example parameters as the PyTorch adapter.

```python
rec = Recorder("My network", framework="keras", loss="mse")
model.fit(inputs, targets, epochs=10, callbacks=[rec.keras_callback()])
rec.save("training.ncrun")
```

## File format, version 1

A UTF-8 JSON object stores version, name, inputSize, features, labels, layers, loss, examples and frames. Each layer has size and activation. Each frame has an increasing epoch and one params entry per dense layer. Weights are indexed [source][destination], biases by destination. Use one frame for a standalone model. Optional per-frame loss, valLoss and accuracy (0–1) feed the training timeline. An example has name, x, optional y, and optional split ("train" or "validation").

Optional image metadata carries width, height, channels (1 or 3), layout ("HWC" or "CHW"), scale, and offset. Values are channel × scale + offset. Input preprocessing must match training. Use a flattened numeric vector for other preprocessing. Standard grayscale in the browser uses rounded display-space luma. Existing Java image datasets may use Java2D color conversion; supply their prepared numeric inputs for exact comparisons.

Use float64 tolerances of 1e-9 for the supplied reference fixture and 1e-5 for typical float32 exports. Floating-point rounding, preprocessing, loss reduction and evaluation mode affect cross-framework comparisons.

