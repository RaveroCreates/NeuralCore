# NeuralCore

**Website & Kaggle branch — interactive Network Lab and remote Java training.**

This branch contains the website integration built on the Java engine. For the standalone AI-assisted Java engine, see [`master`](https://github.com/RaveroCreates/NeuralCore/tree/master). For the original historical Java implementation before the later AI-assisted changes, see [`original-java`](https://github.com/RaveroCreates/NeuralCore/tree/original-java).

[![Live Network Lab](https://img.shields.io/badge/Network%20Lab-Live-9bd67a?style=flat-square)](https://neuralcore.ravero.in/) [![Java](https://img.shields.io/badge/Java-17%2B-orange?style=flat-square)](https://www.oracle.com/java/) [![GitHub Actions](https://img.shields.io/github/actions/workflow/status/RaveroCreates/NeuralCore/kaggle-studio.yml?branch=website-kaggle&style=flat-square&label=Kaggle%20checks)](https://github.com/RaveroCreates/NeuralCore/actions/workflows/kaggle-studio.yml)

**[Explore the live platform → neuralcore.ravero.in](https://neuralcore.ravero.in/)** · [Source code](https://github.com/RaveroCreates/NeuralCore) · [Report an issue](https://github.com/RaveroCreates/NeuralCore/issues/new)

NeuralCore implements the fundamentals of dense neural networks directly in Java, without relying on an external machine learning framework for its numerical engine. It is designed for experimentation, learning, and development: configure the architecture, select mathematical components independently, train a network, and inspect what actually happens to its parameters.

## What makes NeuralCore different?

- **Independent layer configuration:** choose the width, activation, weight initializer, and bias initializer of each hidden layer; configure the output layer separately.
- **Transparent training:** forward propagation, backpropagation, gradient calculation, and parameter updates are implemented in Java.
- **Parallel mini-batch training:** configurable worker threads calculate sample gradients against shared model parameters before batch updates.
- **Interactive inspection:** explore neurons, connections, activations, gradients, model predictions, and recorded training checkpoints.
- **Remote Java execution:** launch private Kaggle notebooks that compile NeuralCore's bundled Java source and use the actual engine to train.
- **Portable recordings:** export and import `.ncrun` recordings; inspect supported dense networks trained with Java, PyTorch, or Keras.

## Explore the Network Lab

![Actual NeuralCore Network Lab showing the bundled Iris model](docs/images/network-lab.png)

*Captured from the built website using its bundled Iris example.*

Open **[neuralcore.ravero.in](https://neuralcore.ravero.in/)**. The bundled Iris example lets you explore a recorded classifier immediately, without connecting Kaggle.

| Workspace | What you can do |
| --- | --- |
| Network visualization | Inspect dense layers, weights, connections, and individual neurons. |
| Input & prediction | Edit numeric inputs and trace how the model responds. |
| Gradient inspection | Examine the loss and sample gradients through the network. |
| Training replay | Move through recorded checkpoints and compare how parameters change. |
| Browser training | Train supported dense networks locally using the browser implementation. |
| Kaggle Training Studio | Configure and submit training to the Java engine on a private Kaggle notebook. |
| Import / export | Open or download `.ncrun` recordings, including supported external-framework exports. |

Browser training uses a separate TypeScript implementation in a Web Worker. Kaggle training runs the Java engine; the two execution paths should not be confused. Recordings can be saved locally in IndexedDB.

## Kaggle Training Studio

![Actual configurable Kaggle Training Studio form](docs/images/training-studio.png)

*Captured from the actual built interface using a simulated account connection; no credentials or live training are included.*

![Training mathematics, learning-rate schedules, execution and recording controls](docs/images/training-controls.png)

![Kaggle notebook execution architecture](docs/images/kaggle-execution.svg)

1. Open the [Network Lab](https://neuralcore.ravero.in/) and choose **Train a network → Kaggle**.
2. Connect your own Kaggle account with an [API token](https://www.kaggle.com/settings/api).
3. Select the Iris example, upload a labeled numeric CSV (up to 512 KiB), or attach a Kaggle dataset using its `owner/slug` reference.
4. Configure your network: hidden layers, individual activations and initializers, output activation, loss, learning-rate schedule, epochs, batch size, worker count, initial row shuffling, and checkpoint interval.
5. Submit the private CPU notebook, check its status, and open the recorded run when it completes.

### How to verify Java execution

The generated notebook bundles the Java source from the deployed version, checks the source SHA-256 digest, compiles it with `javac`, then launches `Save.KaggleTrain`. Python handles notebook orchestration and data preparation; the Java implementation performs neural-network training.

The imported recording includes a **Java execution manifest** with the source digest, Git commit when available, Java runtime, executed command, training configuration, effective worker count, and elapsed time. Download the manifest from the lab and inspect the notebook and its logs on Kaggle. This is useful reproducibility information, not independent cryptographic attestation.

The API token stays in tab memory and is sent to the same-origin API for Kaggle requests. It is not embedded in notebook source. Training notebooks are private, use CPU, and have internet access disabled. A Java 17+ JDK must be available in the notebook environment.

## Supported Java components

| Component | Implementations |
| --- | --- |
| Hidden activations | ReLU, Leaky ReLU, sigmoid, linear (`Null`) |
| Output activations | Softmax, sigmoid (`OSigmoid`), linear (`ONull`) |
| Loss functions | Mean squared error, cross-entropy, binary cross-entropy |
| Uniform weight initialization | He, Xavier, random |
| Normal weight initialization | He, Xavier, random |
| Bias initialization | Zero, small constant, configurable constant (`Random` in the Java API) |
| Learning-rate schedules | Constant, step decay, exponential decay, polynomial decay |
| Training | Sample-wise gradient descent, mini-batch gradient descent, configurable CPU workers |
| Persistence | Java model save/load, explicit CSV snapshots, `.ncrun` checkpoint recording |

Output activation and loss must be compatible. The Training Studio restricts incompatible combinations. The engine also validates shapes, finite numerical values, and component configuration, with contextual exceptions rather than silently continuing on failure.

## Quick start: Java

Use a JDK 17 or newer for the engine and recording toolkit (Java 21 is recommended for the standalone tests). No external ML library is required for the core example.

```sh
git clone https://github.com/RaveroCreates/NeuralCore.git
cd NeuralCore
mkdir -p out
javac -d out $(find src/NeuralNetwork src/Save -name '*.java')
```

Create `Example.java` in the repository root. This example uses different activations and initializers for two hidden layers and trains a small XOR classifier.

```java
import NeuralNetwork.NeuralNetworkCore;
import NeuralNetwork.config.HiddenLayerConfig;
import NeuralNetwork.config.OutputLayerConfig;
import NeuralNetwork.ActivationFunctions.hidden.*;
import NeuralNetwork.ActivationFunctions.output.SoftMax;
import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.Initializer.Weight.Uniform.*;
import NeuralNetwork.Initializer.Bias.ZeroInitializer;
import NeuralNetwork.LearningRate.Constant;
import NeuralNetwork.lossfunction.CrossEntropy;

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

        // epochs, schedule, learning rate, batch size, workers
        model.train(inputs, targets, 200, new Constant(), 0.05, 4, 2);
        System.out.println(model.predict(new double[]{0, 1}));
    }
}
```

```sh
javac -cp out -d out Example.java
java -cp out Example
```

Training outcomes vary with initialization and configuration. The snippet demonstrates the API, not a guaranteed accuracy benchmark. See [independent layer configuration](docs/layer-configuration.md) for the full constructor semantics and compatibility notes.

## Run the website locally

Use Node.js 22.12+ or 24 and npm.

```sh
npm ci
npm run dev
```

```sh
npm run build
npm test
```

Use Node 24 for the test runner. To build the downloadable Java recording toolkit, use a JDK 17+ installation and run `python integrations/build_kit.py`. The hosted frontend uses Vite and React, and the Kaggle API is served through a Vercel function.

## Architecture

```mermaid
flowchart TD
    Lab[Network Lab] --> Browser[Browser worker / TypeScript]
    Lab --> API[Kaggle API integration]
    API --> Notebook[Private Kaggle notebook]
    Notebook --> Java[NeuralCore Java engine]
    Java --> Record[.ncrun checkpoint recording]
    Browser --> Record
    Record --> Lab
    External[Supported PyTorch / Keras exports] --> Record
```

The Java engine is independently usable outside the website. It separates layer configuration, activations, initializers, losses, learning-rate schedules, trainable layers, and recording interfaces. The frontend is a separate visualization and experimentation layer.

## Project structure

```text
NeuralCore/
├── src/
│   ├── NeuralNetwork/     # Core, layers, training, mathematical components
│   ├── Save/              # Persistence, Kaggle runner, checkpoint writer
│   └── ImageResizer/      # Image and dataset utilities
├── lab/                   # React/TypeScript Network Lab and browser trainer
├── api/                   # Vercel API entry point
├── server/                # Kaggle requests and generated notebook logic
├── integrations/          # Java toolkit and external recording adapters
├── tests/                 # Java correctness and performance tests
├── lab-tests/             # Frontend, API and Java notebook tests
├── public/                # Example recordings and downloadable assets
└── docs/                  # Engine configuration, errors and performance
```

## Documentation & testing

| Resource | Description |
| --- | --- |
| [Layer configuration](docs/layer-configuration.md) | Independent components, constructor examples and compatibility |
| [Exception handling](docs/exception-handling.md) | Shape checks, numerical failures and diagnostic context |
| [Performance](docs/performance.md) | Disk-free training, snapshot behavior and reproducible benchmark method |
| [Recording toolkit](integrations/README.md) | `.ncrun` format, Java saves and PyTorch/Keras exports |
| [CI checks](https://github.com/RaveroCreates/NeuralCore/actions/workflows/kaggle-studio.yml) | Frontend build, automated tests and generated Java notebook execution |

Run the Java regression suites with Java 21 in a disposable working directory:

```sh
mkdir -p out
javac -d out $(find src/NeuralNetwork src/Save src/ImageResizer tests -name '*.java')
for test in LayerConfigurationTest ExceptionFlowTest GradientRegressionTest PerformanceRegressionTest BatchTrainingTest; do
  java -cp out "$test" || exit 1
done
```

For the generated notebook integration test, install Node 24, Python 3 and a JDK 17+ and run:

```sh
node --experimental-strip-types lab-tests/kaggle-notebook.mjs
```

The integration test runs generated notebooks locally against the compiled Java engine with custom configurations. Live Kaggle runs depend on the user's account, dataset permissions and available notebook runtime.

## Current scope & roadmap

NeuralCore is an evolving dense-network framework, not a transformer runtime or a replacement for mature production ML frameworks. GPU acceleration and distributed execution are not currently implemented in the core. The managed Kaggle workflow currently accepts numeric labeled CSV classification data; its recording size is limited to 64 MiB.

- [x] Independent dense-layer configurations
- [x] Mini-batch training and parallel CPU workers
- [x] Network visualization and checkpoint inspection
- [x] Configurable Kaggle training and execution manifest
- [ ] Additional layer types, including convolutional and recurrent networks
- [ ] Adam, momentum and RMSProp optimizers
- [ ] Dropout and batch normalization
- [ ] Automatic differentiation and more general computation graphs
- [ ] Broader reproducible benchmarking and hardware acceleration experiments

## Contributing

Feedback, bug reports, test cases, benchmarking contributions and ideas are welcome, particularly from developers working on ML systems in Java.

Fork the repository, make focused changes on a branch, run the relevant tests, and open a pull request. For numerical changes, include a reproducible test case and explain the expected behavior. Please do not include personal datasets, Kaggle tokens, or other credentials.

## Acknowledgments & license

The bundled Iris example uses the [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) by R. A. Fisher (CC BY 4.0). NeuralCore's existing project documentation declares the MIT license.

Built with Java, curiosity, and the belief that machine learning should be understandable from the inside.

**[Launch NeuralCore](https://neuralcore.ravero.in/)**
