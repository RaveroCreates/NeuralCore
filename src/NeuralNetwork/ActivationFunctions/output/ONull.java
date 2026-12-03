package NeuralNetwork.ActivationFunctions.output;

public class ONull implements OutputActivationFunction{

    @Override
    public double[] activate(double[] z) {
        return z;
    }

    @Override
    public double[] derivative(double[] z, double[] activatedA) {
        double[] derivatives = new double[z.length];
        for (int i = 0; i < z.length; i++) {
            derivatives[i] = 1.0;
        }
        return derivatives;
    }
}
