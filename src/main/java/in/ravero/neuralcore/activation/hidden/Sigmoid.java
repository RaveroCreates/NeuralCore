package in.ravero.neuralcore.activation.hidden;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.finite;

public class Sigmoid implements HiddenActivationFunction {
    @Override
    public double activate(double value) {
        finite(value, "Sigmoid activation input");
        value=1+Math.exp(-value);
        return 1/value;
    }

    @Override
    public double derivative(double z,double a) {
        finite(z, "Sigmoid derivative input");
        finite(a, "Sigmoid activation output");
        return a*(1-a);
    }
}
