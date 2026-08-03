package NeuralNetwork.ActivationFunctions.output;

import NeuralNetwork.ActivationFunctions.ActivationFunction;

public interface OutputActivationFunction extends ActivationFunction {
    double[] activate(double[] z);             //z-> a
    double[] derivative(double[]z,double[] activatedA); // ∂a/∂z of each neuron

}
