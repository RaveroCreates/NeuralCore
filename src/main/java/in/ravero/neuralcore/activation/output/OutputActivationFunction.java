package in.ravero.neuralcore.activation.output;

import in.ravero.neuralcore.activation.ActivationFunction;

public interface OutputActivationFunction extends ActivationFunction {
    double[] activate(double[] z);             //z-> a
    double[] derivative(double[]z,double[] activatedA); // ∂a/∂z of each neuron

}
