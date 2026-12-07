package in.ravero.neuralcore.activation.hidden;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.finite;


public class Relu implements HiddenActivationFunction {


    @Override
    public double activate(double value) {
        finite(value, "Relu activation input");
        return Math.max(0,value);
    }

    @Override
    public double derivative(double z,double a) {
        finite(z, "Relu derivative input");
        finite(a, "Relu activation output");
        return z>0?1:0;
    }
}
