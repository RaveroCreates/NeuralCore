package NeuralNetwork.ActivationFunctions.hidden;

public class LeakyRelu implements HiddenActivationFunction {
    private final double alpha = 0.01;

    @Override
    public double activate(double value) {
        return value > 0 ? value : alpha * value;
    }

    @Override
    public double derivative(double z, double a) {
        return z > 0 ? 1.0 : alpha;
    }
}
