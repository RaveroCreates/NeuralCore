package in.ravero.neuralcore.activation.hidden;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.finite;


public class Null implements HiddenActivationFunction{
    @Override
    public double activate(double value) {
        finite(value, "Null activation input");
        return value;
    }

    @Override
    public double derivative(double z, double a) {
        finite(z, "Null derivative input");
        finite(a, "Null activation output");
        return 1;
    }

}
