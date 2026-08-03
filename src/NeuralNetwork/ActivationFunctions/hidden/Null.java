package NeuralNetwork.ActivationFunctions.hidden;

public class Null implements HiddenActivationFunction{
    @Override
    public double activate(double value) {
        return value;
    }

    @Override
    public double derivative(double z, double a) {
        return 1;
    }

}
