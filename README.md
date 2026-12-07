# NeuralCore · Original Java

> Historical implementation by Raghav, before the subsequent AI-assisted fixes and enhancements. The original implementation is preserved at [`4e1d397`](https://github.com/RaveroCreates/NeuralCore/commit/4e1d397e89d272e901e196dc40ab221f2e787a54). This branch now includes an AI-assisted naming and directory-only refactor; no algorithm fixes or training enhancements were applied.

[Enhanced Java engine](https://github.com/RaveroCreates/NeuralCore/tree/master) · [Website & Kaggle branch](https://github.com/RaveroCreates/NeuralCore/tree/website-kaggle) · [Live lab](https://neuralcore.ravero.in/)

![Illustration of the original dense-network architecture and backpropagation](docs/images/dense-network.svg)

> A modular neural network framework built entirely from scratch in Java.

NeuralCore is a lightweight, extensible neural network framework designed to give full control over model architecture, initialization, training, and persistence without relying on external machine learning libraries. It is built from first principles for learning, experimentation, and practical use across multiple classification tasks.

---

## Features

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
src/main/java/in/ravero/neuralcore/
  core/ activation/ initializer/ learningrate/ loss/
  layers/ persistence/ image/ utils/ examples/
docs/legacy-prototypes/
Data/
```

Compile with a compatible JDK (the historical IDE configuration used JDK 25):

```sh
javac -d out $(find src/main/java -name '*.java')
```

Older Java-serialized models may require the historical commit because package names changed.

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
* [x] Cleaner package structure
* [x] Rename temporary folders and files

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
