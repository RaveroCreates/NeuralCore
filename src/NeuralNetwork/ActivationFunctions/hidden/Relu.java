package NeuralNetwork.ActivationFunctions.hidden;

public class Relu implements HiddenActivationFunction {


    @Override
    public double activate(double value) {
        return Math.max(0,value);
    }

    @Override
    public double derivative(double z,double a) {
        return z>0?1:0;
    }
}
