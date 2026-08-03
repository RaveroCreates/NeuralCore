package NeuralNetwork.ActivationFunctions.output;

public class ONull implements OutputActivationFunction{

    @Override
    public double[] activate(double[] z) {
        return z;
    }

    @Override
    public double[] derivative(double[] z, double[] activatedA) {
        for (int i = 0; i < z.length; i++) activatedA[i] = 1;
        return activatedA;
    }
}
