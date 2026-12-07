package in.ravero.neuralcore.loss;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class MeanSquareMethod implements LossFunction {
    @Override
    public double loss(double[] expected, double[] derived) {
        pair(expected, derived, "MeanSquareMethod");
        double sum=0;
        for(int i = 0; i< expected.length; i++)
        {
            double diff= derived[i]-expected[i];
            sum+=diff*diff;
        }
        double value = sum / derived.length;
        finite(value, "MeanSquareMethod loss");
        return value;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        pair(expected, derived, "MeanSquareMethod");
        double[] derivative = new double[expected.length];

        for (int i = 0; i < derivative.length; i++) {
            derivative[i] = (2.0 / derived.length) * (derived[i] - expected[i]);
        }
        vector(derivative, "MeanSquareMethod derivative");
        return derivative;
    }
}
