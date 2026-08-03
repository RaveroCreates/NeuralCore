package NeuralNetwork.ActivationFunctions.hidden;
public class Sigmoid implements HiddenActivationFunction {
    @Override
    public double activate(double value) {
        value=1+Math.exp(-value);
        return 1/value;
    }

    @Override
    public double derivative(double z,double a) {
        return a*(1-a);
    }
}
