package in.ravero.neuralcore.activation.hidden;
import in.ravero.neuralcore.activation.ActivationFunction;

public interface HiddenActivationFunction extends ActivationFunction {
    double activate(double value);     // z-> a
    double derivative(double z,double a); // ∂a/∂z

}
