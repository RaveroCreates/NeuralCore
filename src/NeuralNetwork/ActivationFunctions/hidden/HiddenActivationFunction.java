package NeuralNetwork.ActivationFunctions.hidden;
import NeuralNetwork.ActivationFunctions.ActivationFunction;

public interface HiddenActivationFunction extends ActivationFunction {
    double activate(double value);     // z-> a
    double derivative(double z,double a); // ∂a/∂z

}
