package NeuralNetwork.lossfunction;

public class MeanSquareMethod implements LossFunction {
    @Override
    public double loss(double[] expected, double[] derived) {
        double sum=0;
        for(int i = 0; i< expected.length; i++)
        {
            double diff= derived[i]-expected[i];
            sum+=diff*diff;
        }
        return sum/ derived.length;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        double[] derivative = new double[expected.length];

        for (int i = 0; i < derivative.length; i++) {
            derivative[i] = (2.0 / derived.length) * (derived[i] - expected[i]);
        }
        return derivative;
    }
}
