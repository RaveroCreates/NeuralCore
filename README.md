# NeuralCore

> A modular neural network framework built entirely from scratch in Java.

NeuralCore is a lightweight, extensible neural network framework designed to give full control over model architecture, initialization, training, and persistence without relying on external machine learning libraries. It is built from first principles for learning, experimentation, and practical use across multiple classification tasks.

---

## Features

### Interactive network lab

Open the [live Network Lab](https://neuralcore-jet.vercel.app) to inspect a dense network, edit an input, trace a sample gradient, or replay training. Start with the recorded Iris classifier or import your own `.ncrun` model. The **Field guide** includes a Kaggle notebook and downloadable Java, PyTorch, and Keras tools. Training runs in a browser worker and completed checkpoints are saved in IndexedDB on the current device.

For remote training, choose **Train a network → Kaggle**. Connect a Kaggle API token, select the Iris example, upload a labeled CSV up to 512 KiB, or attach a Kaggle dataset by its `owner/slug`. Choose a target column and numeric feature columns by supplying a CSV containing those columns. Set the layer widths, epochs, batch size, and learning rate, then choose **Start on Kaggle**. The lab submits a private CPU notebook that compiles the bundled Java sources from the deployed revision (Java 17+ JDK required). The Training Studio supports independent hidden/output layer activations and initializers, compatible losses, learning-rate schedules, batch size, worker count, initial row shuffling and checkpoint intervals. The imported run includes an execution manifest with source SHA-256, Git commit when available, Java version, command, configuration and elapsed time. Choose **Open recorded run** when the job finishes to inspect predictions and replay epochs. Reconnect after a refresh to recover job references stored on this device. The token is held in tab memory. The same-origin API is available in both Vite development and the Vercel deployment.

Run the frontend with Node 22.12+ or 24 and `npm ci`, then `npm run dev`. Use `npm run build` for a production build and `npm test` on Node 24 for the reference calculations. See [the recording toolkit](integrations/README.md) for model conversion and the run format. To rebuild its downloadable ZIP, set `JAVA_HOME` to a JDK 17+ installation and run `python integrations/build_kit.py`.

The bundled example uses the [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) by R. A. Fisher, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Regenerate the example checkpoints with `node lab-tests/make-demo.ts` on Node 24.

### Java engine

* Fully customizable neural network architecture
* Forward propagation and backpropagation from scratch
* Hidden and output activation functions
* Multiple weight and bias initialization strategies
* Multiple loss functions
* Learning rate schedules
* Model saving and loading
* Training utilities and visualization helpers
* Designed to be easy to extend with custom components

---

## Supported Components

### Activation Functions

#### Hidden Layers

* ReLU
* Leaky ReLU
* Sigmoid
* Linear

#### Output Layers

* SoftMax
* OSigmoid
* ONull

### Loss Functions

* MeanSquareMethod
* CrossEntropy
* BCrossEntropy

### Learning Rate Schedules

* Constant
* StepDecay
* ExponentialDecay
* PolynomialDecay

### Weight Initialization

#### Uniform

* HeInitialization
* XavierInitialization
* RandomInitialization

#### Normal

* HeNormalInitialization
* XavierNormalInitialization
* RandomNormalInitialization

### Bias Initialization

* ZeroInitializer
* SmallConstantInitialization
* Random

---

## Project Structure

```text
NeuralCore/
├── Data/
│   ├── Input/
│   │   └── inputLayer.csv
│   ├── Weights/
│   │   ├── hiddenLayer1.csv
│   │   ├── hiddenLayer2.csv
│   │   ├── hiddenLayer3.csv
│   │   └── outputLayer.csv
│   ├── Bias/
│   │   ├── hiddenLayer1.csv
│   │   ├── hiddenLayer2.csv
│   │   ├── hiddenLayer3.csv
│   │   └── outputLayer.csv
│   └── save.txt
├── src/
│   ├── DataSetGenerator.java
│   ├── Model.java
│   ├── ImageResizer/
│   │   ├── DatasetToBinary.java
│   │   └── ImageResize.java
│   ├── NeuralNetwork/
│   │   ├── NeuralNetworkCore.java
│   │   ├── ActivationFunctions/
│   │   │   ├── hidden/
│   │   │   │   ├── HiddenActivationFunction.java
│   │   │   │   ├── LeakyRelu.java
│   │   │   │   ├── Null.java
│   │   │   │   ├── Relu.java
│   │   │   │   └── Sigmoid.java
│   │   │   └── output/
│   │   │       ├── ONull.java
│   │   │       ├── OSigmoid.java
│   │   │       ├── OutputActivationFunction.java
│   │   │       └── SoftMax.java
│   │   ├── Initializer/
│   │   │   ├── CompositeInitializer.java
│   │   │   ├── Bias/
│   │   │   │   ├── BiasInitializer.java
│   │   │   │   ├── Random.java
│   │   │   │   ├── SmallConstantInitialization.java
│   │   │   │   └── ZeroInitializer.java
│   │   │   └── Weight/
│   │   │       ├── WeightInitializer.java
│   │   │       ├── Normal/
│   │   │       │   ├── HeNormalInitialization.java
│   │   │       │   ├── Normal.java
│   │   │       │   ├── RandomNormalInitialization.java
│   │   │       │   └── XavierNormalInitialization.java
│   │   │       └── Uniform/
│   │   │           ├── HeInitialization.java
│   │   │           ├── RandomInitialization.java
│   │   │           ├── Uniform.java
│   │   │           └── XavierInitialization.java
│   │   ├── layers/
│   │   │   ├── InputLayer.java
│   │   │   ├── TrainableLayer.java
│   │   │   ├── hidden/
│   │   │   │   ├── HiddenLayer.java
│   │   │   │   └── HiddenLayerInterface.java
│   │   │   └── output/
│   │   │       ├── OutputLayer.java
│   │   │       └── OutputLayerInterface.java
│   │   ├── LearningRate/
│   │   │   ├── Constant.java
│   │   │   ├── ExponentialDecay.java
│   │   │   ├── LearningRateInterface.java
│   │   │   ├── PolynomialDecay.java
│   │   │   └── StepDecay.java
│   │   └── lossfunction/
│   │       ├── BCrossEntropy.java
│   │       ├── CrossEntropy.java
│   │       ├── LossFunction.java
│   │       └── MeanSquareMethod.java
│   ├── Save/
│   │   └── SaveNeuralNetwork.java
│   ├── utils/
│   │   ├── DrawPanel28x28.java
│   │   └── LossPlotter.java
│   └── zzzzzzzzzzz/
│       ├── Main.java
│       ├── Main3.java
│       ├── Main4.java
│       ├── Txt
│       └── NNFileManager/
│           ├── NNFileManager.java
│           ├── NNFileSplitter.java
│           ├── TriFunction.java
│           ├── Biases/
│           │   └── Biases.java
│           ├── MetaData/
│           │   ├── MetaData.java
│           │   ├── Section.java
│           │   ├── HiddenLayer/
│           │   │   └── HiddenLayer.java
│           │   ├── InputLayer/
│           │   │   └── InputLayer.java
│           │   ├── LossFunction/
│           │   │   └── LossFunction.java
│           │   └── OutputLayer/
│           │       └── OutputLayer.java
│           └── Weights/
│               └── Weights.java
├── .gitignore
├── Nerual Network.iml
└── README.md
```

---

## Example Usage

```java
NeuralNetworkCore nn = new NeuralNetworkCore(
    5003,
    new int[]{512, 256, 128, 64, 32},
    new LeakyRelu(),
    new CompositeInitializer(
        new HeInitialization(),
        new SmallConstantInitialization()
    ),
    5,
    new OSigmoid(),
    new CompositeInitializer(
        new HeInitialization(),
        new SmallConstantInitialization()
    ),
    new BCrossEntropy()
);
```

---

## Use Cases

NeuralCore has been used for:

* ECG classification
* Traffic light recognition
* Handwritten digit recognition
* Custom neural network experiments

---

## Why NeuralCore?

Most deep learning libraries hide the math. NeuralCore was built to expose the full pipeline so you can understand how neural networks work internally, modify every component, and experiment freely with different architectures and training strategies.

---

## Technologies

* Java
* Object-Oriented Programming
* Backpropagation
* Gradient Descent
* Matrix Operations
* File-based model persistence

---

## Roadmap

* [ ] CNN support
* [ ] RNN support
* [ ] Dropout
* [ ] Batch Normalization
* [ ] Adam Optimizer
* [ ] Momentum
* [ ] RMSProp
* [ ] Mini-batch training
* [ ] Automatic differentiation
* [ ] Cleaner package structure
* [ ] Rename temporary folders and files

---

## Contributing

Contributions, bug reports, and feature suggestions are welcome.

1. Fork the repository
2. Create a branch
3. Make your changes
4. Open a pull request

---

## License

This project is licensed under the MIT License.

---

**NeuralCore** is an educational and extensible neural network framework built from scratch in Java.
