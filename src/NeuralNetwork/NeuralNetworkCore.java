package NeuralNetwork;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.LearningRate.LearningRateInterface;
import NeuralNetwork.ActivationFunctions.hidden.HiddenActivationFunction;
import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
import NeuralNetwork.layers.hidden.HiddenLayer;
import NeuralNetwork.layers.InputLayer;
import NeuralNetwork.layers.output.OutputLayer;
import NeuralNetwork.lossfunction.LossFunction;

import java.io.Serializable;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;

public class NeuralNetworkCore implements Serializable {
    private static final long serialVersionUID = -1172907009616769331L;

     public InputLayer inputLayer;
     public ArrayList<HiddenLayer> hiddenLayers = new ArrayList<>();
    public OutputLayer outputLayer;
     public LossFunction lossFunction;
     public String[] labels;
     private transient boolean forwardReady;

    public NeuralNetworkCore(int inputSize, int[] hiddenNeuronsSize, HiddenActivationFunction hiddenActivationFunction,
                             CompositeInitializer hiddenInitializer, int outputSize, OutputActivationFunction outputActivationFunction, CompositeInitializer outputInitializer, LossFunction lossFunction) throws InterruptedException {
        require(inputSize > 0 && outputSize > 0, Code.CONFIGURATION, "Input and output sizes must be positive");
        require(lossFunction != null && outputInitializer != null, Code.CONFIGURATION, "Loss function and output initializer are required");
        if (hiddenNeuronsSize != null && hiddenNeuronsSize.length > 0) {
            require(hiddenInitializer != null && hiddenActivationFunction != null, Code.CONFIGURATION, "Hidden layers require an initializer and activation");
            for (int i = 0; i < hiddenNeuronsSize.length; i++)
                require(hiddenNeuronsSize[i] > 0, Code.CONFIGURATION, "Hidden layer " + (i + 1) + " must have positive size");
        }
        try {
        int prevlength=inputSize;
        this.lossFunction=lossFunction;
        inputLayer = new InputLayer(inputSize);

        if(hiddenNeuronsSize!=null) {
            for (int i = 0; i < hiddenNeuronsSize.length; i++) {
                if(i==hiddenNeuronsSize.length-1)
                    hiddenLayers.add(new HiddenLayer(prevlength, hiddenNeuronsSize[i],outputSize,hiddenNeuronsSize,hiddenInitializer, hiddenActivationFunction, i + 1));
                else
                    hiddenLayers.add(new HiddenLayer(prevlength, hiddenNeuronsSize[i],hiddenNeuronsSize[i+1],hiddenNeuronsSize,hiddenInitializer,hiddenActivationFunction, i + 1));
                prevlength = hiddenNeuronsSize[i];
            }
        }
        if (outputSize > prevlength) throw error(Code.CONFIGURATION, "Output size " + outputSize + " exceeds previous layer size " + prevlength + " (current architecture restriction)");
        outputLayer = new OutputLayer(prevlength,outputSize,outputSize,outputInitializer,outputActivationFunction);        // Optional: pass prebuilt output layer
        } catch (RuntimeException e) {
            throw context(Code.NETWORK, "Network construction failed", e);
        }
    }

    // Simple forward pass through layers
    public double[] forward(double[] input) {
        forwardReady = false;
        try {
        inputLayer.setNeuronsValue(input);
        double[] currentOutput = inputLayer.getNeuronsValue();

        for (HiddenLayer hl : hiddenLayers) {
            currentOutput = hl.forward(currentOutput);
//            System.out.println("Output for "+hl.layerNumber+" "+Arrays.toString(currentOutput));
//            System.out.println();
        }

//       System.out.println("Output Layer Output"+Arrays.toString(outputLayer.forward(currentOutput)));
//        System.out.println();
        double[] result = outputLayer.forward(currentOutput);
        forwardReady = true;
        return result;

        } catch (RuntimeException e) {
            throw context(Code.NETWORK, "Forward propagation failed", e);
        }
    }

    /**
     * Returns the predicted class index. A single sigmoid output is treated
     * as a binary classifier with a threshold of 0.5; use forward() for regression.
     */
    public int predict(double[] input) {
        double[] output = forward(input);
        if (output.length == 0) {
            throw error(Code.STATE, "Cannot predict with an empty output layer");
        }
        if (output.length == 1) {
            return output[0] >= 0.5 ? 1 : 0;
        }

        int maxIndex = 0;
        for (int i = 1; i < output.length; i++) {
            if (output[i] > output[maxIndex]) {
                maxIndex = i;
            }
        }
        return maxIndex;
    }

    // Backward pass: backpropagation
    public void backward(double[] expected,double learningRate) {
        learningRate(learningRate);
        try {
        generateDelta(expected);

        outputLayer.updateLayer(learningRate);

        for(int i = hiddenLayers.size() - 1; i >= 0; i--) {
            HiddenLayer currentLayer = hiddenLayers.get(i);
            currentLayer.updateLayer(learningRate);
        }

        } catch (RuntimeException e) {
            forwardReady = false;
            throw context(Code.NETWORK, "Backpropagation or parameter update failed; parameters may be partially updated", e);
        }
    }

    public void generateDelta(double[] expected)
    {
        require(forwardReady, Code.STATE, "Run a successful forward pass before calculating gradients");
        shape(expected, outputLayer.getSize(), "Target");
        vector(expected, "Target");
        try {
        // Calculate delta
        outputLayer.calculateDelta(expected, lossFunction);

        // For hidden layers, backpropagation delta starting from last hidden layer
        double[] nextDelta = outputLayer.getDelta();
        double[][] nextWeights = outputLayer.getWeights();

        for (int i = hiddenLayers.size() - 1; i >= 0; i--) {
            HiddenLayer currentLayer = hiddenLayers.get(i);

            currentLayer.calculateDelta(nextWeights,nextDelta);

            // Prepare for next iteration
            nextDelta = currentLayer.getDelta();
            nextWeights = currentLayer.getWeights();
        }

        } catch (RuntimeException e) {
            throw context(Code.NETWORK, "Gradient calculation failed", e);
        }
    }

    public double[] train(double[][] inputs, double[][] targets, int epochs, LearningRateInterface learningRateInterface, double initialLearningRate) {
        require(inputs != null && targets != null && inputs.length > 0 && inputs.length == targets.length,
                Code.SHAPE, "Training requires nonempty inputs and one target per sample");
        require(epochs > 0 && learningRateInterface != null, Code.CONFIGURATION, "Training requires positive epochs and a learning-rate schedule");
        learningRate(initialLearningRate);
        double[] loss= new double[epochs];
        if (learningRateInterface instanceof NeuralNetwork.LearningRate.PolynomialDecay) {
             ((NeuralNetwork.LearningRate.PolynomialDecay) learningRateInterface).maxEpoch=epochs;
        }

        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            double lr;
            try {
                lr = learningRateInterface.getLearningRate(epoch,initialLearningRate);
                learningRate(lr);
            } catch (RuntimeException e) {
                throw context(Code.TRAINING, "Epoch " + (epoch + 1) + ": learning rate schedule " + learningRateInterface.getClass().getSimpleName(), e);
            }

            // Loop over all training examples
            for (int i = 0; i < inputs.length; i++) {
                try {
                if (Thread.currentThread().isInterrupted()) throw error(Code.INTERRUPTED, "Training interrupted");
                double[] input = inputs[i];
                double[] target = targets[i];

                // 1️⃣ Forward propagation
                double[] output = forward(input);

                // 2️⃣ Compute loss for this sample
                double sampleLoss;
                try {
                    shape(target, output.length, "Target");
                    vector(target, "Target");
                    sampleLoss = lossFunction.loss(target, output);
                    finite(sampleLoss, "Loss");
                    finite(totalLoss + sampleLoss, "Accumulated loss");
                } catch (RuntimeException e) {
                    throw context(Code.LOSS, lossFunction.getClass().getSimpleName() + " loss calculation failed", e);
                }
                totalLoss += sampleLoss;

                // 3️⃣ Backpropagation
                backward(target,lr);
                } catch (RuntimeException e) {
                    forwardReady = false;
                    throw context(Code.TRAINING, "Epoch " + (epoch + 1) + "/" + epochs + ", sample " + (i + 1) + "/" + inputs.length + " failed", e);
                }
            }
            loss[epoch]=totalLoss / inputs.length;

            System.out.println("Epoch " + (epoch + 1) + ", Loss: " + (totalLoss / inputs.length));
        }
        return loss;
    }

    /** Explicit debug snapshot, using the original data/ directory layout. */
    public void exportCsvSnapshot() {
        exportCsvSnapshot(Path.of("data"));
    }

    /**
     * Export the current weights, biases and last accepted input (if available).
     * No CSV files are created by construction, forward propagation or training.
     * Use a separate directory per model or snapshot to avoid overwriting exports.
     * Call this outside training; like training, the network is not thread-safe.
     */
    public void exportCsvSnapshot(Path directory) {
        require(directory != null, Code.CONFIGURATION, "CSV snapshot directory is required");
        try {
            for (int i = 0; i < hiddenLayers.size(); i++) {
                String name = "hiddenLayer" + (i + 1) + ".csv";
                hiddenLayers.get(i).exportCsv(directory.resolve("Weights").resolve(name),
                        directory.resolve("Bias").resolve(name));
            }
            outputLayer.exportCsv(directory.resolve("Weights/outputLayer.csv"),
                    directory.resolve("Bias/outputLayer.csv"));
            if (inputLayer.getNeuronsValue() != null) {
                inputLayer.exportCsv(directory.resolve("Input/inputLayer.csv"));
            }
        } catch (RuntimeException e) {
            throw context(Code.PERSISTENCE, "CSV snapshot export failed: " + directory, e);
        }
    }

    public String hiddenLayerWeights() {
        StringBuilder sb = new StringBuilder();
        sb.append("[HiddenLayer Weights]\n");
        int layerIndex = 1;
        for (HiddenLayer hiddenLayer : hiddenLayers) {
            double[][] weights = hiddenLayer.getWeights();
            sb.append("[Layer ").append(layerIndex).append("]\n");

            for (double[] row : weights) {
                sb.append(Arrays.toString(row));
                sb.append("\n");
            }

            sb.append("[/Layer").append(layerIndex).append("]\n");
            layerIndex++;
        }
        sb.append("[/HiddenLayer Weights]");

        return sb.toString();
    }

    public String hiddenLayerBiases() {
        StringBuilder sb = new StringBuilder();
        int layerIndex = 1;
        sb.append("[HiddenLayer Biases]\n");
        for (HiddenLayer hiddenLayer : hiddenLayers) {
            double[] biases = hiddenLayer.getBiases();
            sb.append("[Layer ").append(layerIndex).append("]\n");
            sb.append(Arrays.toString(biases)).append("\n");
            sb.append("[/Layer ").append(layerIndex).append("]\n");
            layerIndex++;
        }
        sb.append("[/HiddenLayer Biases]");
        return sb.toString();
    }



    public String outputLayerWeights() {
        StringBuilder sb = new StringBuilder();
        double[][] weights = outputLayer.getWeights();

        sb.append("[OutputLayer Weights]\n");

        for (double[] row : weights) {
            sb.append(Arrays.toString(row));
            sb.append("\n");
        }
        sb.append("[/OutputLayer Weights]");
        return sb.toString();
    }


    public String outputLayerBiases() {
        StringBuilder sb= new StringBuilder();
        double[] biases = outputLayer.getBiases();
        sb.append("[OutputLayer Biases]\n");
        sb.append(Arrays.toString(biases)); // Remove last comma and space
        sb.append("\n[/OutputLayer Biases]");
        return sb.toString();
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder().append(inputLayer).append("\n");
        for (HiddenLayer layer : hiddenLayers) sb.append(layer).append("\n");
        return sb.append(outputLayer).append("\n[LossFunction]\nLossFunction: ")
                .append(lossFunction.getClass().getSimpleName()).append(",\n[/LossFunction]").toString();
    }

    public void setLabels(String[] labels) {
        this.labels = labels;
    }
}
