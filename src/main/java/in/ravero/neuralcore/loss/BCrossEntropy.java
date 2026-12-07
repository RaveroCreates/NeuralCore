package in.ravero.neuralcore.loss;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class BCrossEntropy implements LossFunction {

    @Override
    public double loss(double[] expected, double[] derived) {
        pair(expected, derived, "BCrossEntropy");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] < 0 || expected[i] > 1 || derived[i] < 0 || derived[i] > 1)
                throw error(Code.LOSS, "Probability loss expects values in [0,1] at index " + i);
        }
        double epsilon = 1e-15; // to prevent log(0)
        double totalLoss = 0;
        for (int i = 0; i < expected.length; i++) {
            double y = expected[i];
            double yHat = Math.min(Math.max(derived[i], epsilon), 1 - epsilon);
            totalLoss += - (y * Math.log(yHat) + (1 - y) * Math.log(1 - yHat));
        }
        finite(totalLoss, "BCrossEntropy loss");
        return totalLoss;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        pair(expected, derived, "BCrossEntropy");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] < 0 || expected[i] > 1 || derived[i] < 0 || derived[i] > 1)
                throw error(Code.LOSS, "Probability loss expects values in [0,1] at index " + i);
        }
        double epsilon = 1e-15;
        double[] grad = new double[expected.length];
        for (int i = 0; i < expected.length; i++) {
            double y = expected[i];
            double yHat = Math.min(Math.max(derived[i], epsilon), 1 - epsilon);
            grad[i] = - (y / yHat) + ((1 - y) / (1 - yHat));  // dC/da
        }
        vector(grad, "BCrossEntropy derivative");
        return grad;
    }
}
