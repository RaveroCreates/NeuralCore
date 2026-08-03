package NeuralNetwork.layers.output;

import NeuralNetwork.lossfunction.LossFunction;

public interface OutputLayerInterface {
    /**
     * Perform the backward pass specific to output layer,
     * using expected output and loss function to compute delta.
     */
    void calculateDelta(double[] expected, LossFunction lossFunction);
    double[] predict(double[] output);
}
