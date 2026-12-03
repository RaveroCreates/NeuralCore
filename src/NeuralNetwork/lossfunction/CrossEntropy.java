package NeuralNetwork.lossfunction;

public class CrossEntropy implements LossFunction{
    @Override
    public double loss(double[] expected, double[] derived) {
        double sum = 0.0;
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] == 0.0) continue;
            sum -= expected[i] * Math.log(Math.max(derived[i], Double.MIN_VALUE));
        }
        return sum;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        double[] derivative = new double[expected.length];
        for (int i = 0; i < expected.length; i++) {
            derivative[i]=-expected[i]/(derived[i]+ 1e-15);

        }
        return derivative;
    }
}
