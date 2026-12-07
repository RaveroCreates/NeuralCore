package in.ravero.neuralcore.activation.hidden;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.finite;


public class LeakyRelu implements HiddenActivationFunction {
    private final double alpha = 0.01;

    @Override
    public double activate(double value) {
        finite(value, "LeakyRelu activation input");
        return value > 0 ? value : alpha * value;
    }

    @Override
    public double derivative(double z, double a) {
        finite(z, "LeakyRelu derivative input");
        finite(a, "LeakyRelu activation output");
        return z > 0 ? 1.0 : alpha;
    }
}
