package in.ravero.neuralcore.loss;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class CrossEntropy implements LossFunction{
    @Override
    public double loss(double[] expected, double[] derived) {
        pair(expected, derived, "CrossEntropy");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] < 0 || expected[i] > 1 || derived[i] < 0 || derived[i] > 1)
                throw error(Code.LOSS, "Probability loss expects values in [0,1] at index " + i);
        }
        double sum = 0.0;
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] == 0.0) continue;
            sum -= expected[i] * Math.log(Math.max(derived[i], Double.MIN_VALUE));
        }
        finite(sum, "CrossEntropy loss");
        return sum;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        pair(expected, derived, "CrossEntropy");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] < 0 || expected[i] > 1 || derived[i] < 0 || derived[i] > 1)
                throw error(Code.LOSS, "Probability loss expects values in [0,1] at index " + i);
        }
        double[] derivative = new double[expected.length];
        for (int i = 0; i < expected.length; i++) {
            derivative[i]=-expected[i]/(derived[i]+ 1e-15);

        }
        vector(derivative, "CrossEntropy derivative");
        return derivative;
    }
}
