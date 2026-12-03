# Independent dense layer configuration (Phase 2)

Each hidden layer can have its own activation and composite initializer. The output layer has its own vector activation and initializer. The loss remains an independent network-level component. The forward, delta and parameter-update equations are unchanged.

```java
import NeuralNetwork.NeuralNetworkCore;
import NeuralNetwork.config.HiddenLayerConfig;
import NeuralNetwork.config.OutputLayerConfig;
import NeuralNetwork.ActivationFunctions.hidden.*;
import NeuralNetwork.ActivationFunctions.output.*;
import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.Initializer.Weight.Uniform.*;
import NeuralNetwork.Initializer.Bias.ZeroInitializer;
import NeuralNetwork.lossfunction.CrossEntropy;
import NeuralNetwork.LearningRate.Constant;

var nn = new NeuralNetworkCore(
    1024,
    new HiddenLayerConfig[] {
        new HiddenLayerConfig(256, new LeakyRelu(),
            new CompositeInitializer(new HeInitialization(), new ZeroInitializer())),
        new HiddenLayerConfig(128, new Sigmoid(),
            new CompositeInitializer(new XavierInitialization(), new ZeroInitializer()))
    },
    new OutputLayerConfig(10, new SoftMax(),
        new CompositeInitializer(new XavierInitialization(), new ZeroInitializer())),
    new CrossEntropy()
);

// Existing training API: nn.train(inputs, targets, 100, new Constant(), 0.01);
```

## Compatibility and semantics

- The original eight-argument constructor remains available. It delegates to the new constructor with the same shared component references, preserving existing caller behavior for valid configurations.
- The new four-argument constructor accepts an ordered array of `HiddenLayerConfig`. Empty or null arrays mean no hidden layers. An output configuration is required; its null activation selects the existing identity output activation (`ONull`). Hidden activations must be non-null; use the hidden `Null` class for identity.
- All positive layer widths are supported, including an output wider than the previous layer. A weight matrix always has `previousSize` rows and `currentSize` columns. Custom weight initializers still receive `(fanIn, size, fanOut)`: `fanOut` is the next hidden/output width, and for the terminal layer it remains the output width (legacy convention).
- Config records are immutable holders of component references, not deep copies of the components. Create separate instances for layers that need independent mutable component state. The records are used during construction, not stored in the serialized model. The existing serial version identifiers are unchanged.
- The existing Softmax/CrossEntropy compatibility restriction and extreme-probability numerical limitations are unchanged. This does not add non-element-wise hidden activations or new optimizers.

## Failure reporting

The entire configuration is checked before initializing weights. Invalid configurations have root code `CONFIGURATION`. Construction errors have a top-level `NETWORK` code and a layer-specific `LAYER` context; initializer errors retain their original cause and root code, such as `SHAPE`, `NUMERICAL`, `INITIALIZATION` or `INTERRUPTED`.

```java
try {
    // Construct, train, or run the model.
} catch (NeuralNetwork.exceptions.NeuralCoreException e) {
    System.err.println(e.diagnostic());
}
```

An example with a malformed initializer in the second hidden layer:

```
[NETWORK] Network construction failed
  Caused by: [LAYER] Hidden layer 2 (5 -> 2, next size 4) construction failed
  Caused by: [INITIALIZATION] ...
  Caused by: [SHAPE] Weight row 0: expected 2 values, got 3
```

## Verification

With Java 21, compile the core, save/dataset helpers, and standalone tests from the repository root:

```sh
javac -d out $(find src/NeuralNetwork src/Save src/ImageResizer tests -name '*.java')
java -cp out LayerConfigurationTest
java -cp out ExceptionFlowTest
java -cp out GradientRegressionTest
java -cp out PerformanceRegressionTest
```

The new test suite checks mixed activations and initializers, expanding layers, old/new constructor equivalence, initializer arguments, validation-before-initialization, original causes, interruption, and serialization. Run the tests in a disposable working directory when checking file exports.
