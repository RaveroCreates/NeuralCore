# NeuralCore

**A modular neural network engine built from scratch in Java.**

NeuralCore began as a personal project to understand and implement neural networks from first principles. The original Java implementation contains the network mathematics and modular components. Later, AI-assisted development helped extend, test, and optimize the engine. The interactive website is a separate branch, not part of the original Java project.

## Three versions

| Version | Branch | Scope |
| --- | --- | --- |
| Original Java | [original-java](https://github.com/RaveroCreates/NeuralCore/tree/original-java) | Historical source snapshot before the later fixes and AI-assisted engine improvements |
| Enhanced Java engine | [master](https://github.com/RaveroCreates/NeuralCore/tree/master) (this branch) | Original foundation plus AI-assisted correctness fixes, independent layer configuration, mini-batch training and reusable CPU workers |
| Website & Kaggle | [website-kaggle](https://github.com/RaveroCreates/NeuralCore/tree/website-kaggle) | Interactive Network Lab, visualization, browser training and remote Java training on Kaggle |

**[Live Network Lab](https://neuralcore.ravero.in/)** — the optional website is maintained separately from the Java engine.

The original version is preserved at [`4e1d397`](https://github.com/RaveroCreates/NeuralCore/commit/4e1d397e89d272e901e196dc40ab221f2e787a54). The Java engine in this branch is based on the pre-website version at [`423f64a`](https://github.com/RaveroCreates/NeuralCore/commit/423f64aabef7992b20a2f14c9823fcd90c508bb7), immediately after reusable mini-batch worker threads were added. This distinction makes the evolution of the personal project and the later AI-assisted changes explicit.

## Java engine

![Illustrative dense neural network and gradient flow](docs/images/dense-network.svg)

The core implements forward propagation, backpropagation, loss calculation, weight initialization, learning-rate scheduling and parameter updates without an external machine-learning framework.

### Original foundation

- Configurable dense neural networks, including hidden and output layers.
- Forward propagation and backpropagation.
- Activation functions, weight and bias initializers, losses and learning-rate schedules.
- Model persistence and CSV data utilities.
- Experimental classification examples.

### Later AI-assisted improvements

- Corrections to prediction, initializer dimensions, loss calculations and activation derivatives.
- Structured exceptions with numerical and shape validation.
- Independent configuration for every hidden layer and the output layer.
- Removal of unnecessary CSV writes and artificial initialization delays.
- Separate calculation state from model parameters.
- Memory-efficient mini-batch gradient accumulation.
- Reusable worker threads using `wait()` and `notifyAll()`, with parameter updates after each batch.
- Regression and performance tests.

## Supported components

| Component | Implementations |
| --- | --- |
| Hidden activations | ReLU, Leaky ReLU, sigmoid, linear |
| Output activations | Softmax, sigmoid, linear |
| Loss functions | Mean squared error, cross-entropy, binary cross-entropy |
| Weight initialization | He, Xavier and random (uniform and normal variants) |
| Bias initialization | Zero, small constant and custom constant |
| Learning rates | Constant, step decay, exponential decay, polynomial decay |
| Training | Sample-wise and mini-batch gradient descent; parallel CPU workers |
| Persistence | Java model save/load and explicit CSV snapshots |

The output activation and loss must be compatible. The engine currently supports dense networks; CNNs, RNNs, transformers and GPU execution are not implemented.

## Quick start

Requires Java 21 for the documented regression suite. Clone this Java-only branch:

```sh
git clone --branch master https://github.com/RaveroCreates/NeuralCore.git
cd NeuralCore
mvn clean verify
```

Create `Example.java`:

```java
import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.config.HiddenLayerConfig;
import in.ravero.neuralcore.config.OutputLayerConfig;
import in.ravero.neuralcore.activation.hidden.*;
import in.ravero.neuralcore.activation.output.SoftMax;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.*;
import in.ravero.neuralcore.initializer.bias.ZeroInitializer;
import in.ravero.neuralcore.learningrate.Constant;
import in.ravero.neuralcore.loss.CrossEntropy;

public class Example {
    public static void main(String[] args) {
        var model = new NeuralNetworkCore(
            2,
            new HiddenLayerConfig[] {
                new HiddenLayerConfig(8, new Relu(),
                    new CompositeInitializer(new HeInitialization(),
                                             new ZeroInitializer())),
                new HiddenLayerConfig(4, new Sigmoid(),
                    new CompositeInitializer(new XavierInitialization(),
                                             new ZeroInitializer()))
            },
            new OutputLayerConfig(2, new SoftMax(),
                new CompositeInitializer(new XavierInitialization(),
                                         new ZeroInitializer())),
            new CrossEntropy()
        );

        double[][] inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        double[][] targets = {{1, 0}, {0, 1}, {0, 1}, {1, 0}};

        // Epochs, learning-rate schedule, initial rate, batch size, workers
        model.train(inputs, targets, 200, new Constant(), 0.05, 4, 2);
        System.out.println(model.predict(new double[]{0, 1}));
    }
}
```

```sh
javac -cp target/classes -d out Example.java
java -cp target/classes:out Example
```

This illustrates the training API; accuracy depends on architecture, initialization and training settings.

## Mini-batch and multithreaded training

![Parallel mini-batch computation and synchronized weight update](docs/images/parallel-training.svg)

Each batch uses a shared snapshot of model parameters. Workers calculate sample-level results using independent calculation state; the engine combines gradients and applies the parameter update before starting the next batch. Worker threads are reused instead of created for every batch.

```java
// Single worker
model.train(inputs, targets, 100, new Constant(), 0.01, 32, 1);

// Four workers (limited by the available batch/data size)
model.train(inputs, targets, 100, new Constant(), 0.01, 32, 4);
```

## Repository structure

```text
pom.xml
src/main/java/in/ravero/neuralcore/
  core/          # Network engine
  activation/    # Hidden and output activations
  initializer/   # Weight and bias initialization
  learningrate/  # Learning-rate schedules
  loss/          # Loss functions
  layers/        # Layer implementations
  config/        # Layer configuration
  exceptions/    # Diagnostics
  persistence/   # Model save/load
  image/         # Image and dataset utilities
  utils/         # Utilities
  examples/      # Runnable examples
src/test/java/in/ravero/neuralcore/regression/
docs/legacy-prototypes/ # Archived unfinished experiments
Data/                  # Historical model/data artifacts
```

## Documentation and tests

- [Independent layer configuration](docs/layer-configuration.md)
- [Exception handling](docs/exception-handling.md)
- [Performance improvements](docs/performance.md)

```sh
mvn clean verify
```

The regression suite runs during Maven's integration-test phase. The JAR is built locally at `target/neuralcore-1.0.0-SNAPSHOT.jar` (not published to Maven Central). Use JDK 21 and Maven 3.8+.

**Migration:** package names have changed. Previously serialized Java models and datasets are not guaranteed to load in this version. Use the historical revision `9fc8953` to read older artifacts; do not deserialize untrusted files. The numerical engine and training algorithms are unchanged.

Run these commands in a disposable working directory when testing persistence or snapshot exports.

## Roadmap

- Additional optimizers, including momentum, Adam and RMSProp.
- Convolutional and recurrent layer types.
- Dropout and normalization.
- Further correctness testing and reproducible CPU benchmarks.

## Contributing

Feedback, reproducible bug reports, tests and ideas for Java machine learning are welcome. For changes to the numerical engine, explain the expected mathematical behavior and include a regression test. Website changes belong on [`website-kaggle`](https://github.com/RaveroCreates/NeuralCore/tree/website-kaggle).

The original implementation is kept separate so the historical personal work is not confused with subsequent AI-assisted development.

