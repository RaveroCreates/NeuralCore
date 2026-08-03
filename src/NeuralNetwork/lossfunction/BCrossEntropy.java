package NeuralNetwork.lossfunction;

public class BCrossEntropy implements LossFunction {

    @Override
    public double loss(double[] expected, double[] derived) {
        double epsilon = 1e-15; // to prevent log(0)
        double totalLoss = 0;
        for (int i = 0; i < expected.length; i++) {
            double y = expected[i];
            double yHat = Math.min(Math.max(derived[i], epsilon), 1 - epsilon);
            totalLoss += - (y * Math.log(yHat) + (1 - y) * Math.log(1 - yHat));
        }
        return totalLoss;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        double epsilon = 1e-15;
        double[] grad = new double[expected.length];
        for (int i = 0; i < expected.length; i++) {
            double y = expected[i];
            double yHat = Math.min(Math.max(derived[i], epsilon), 1 - epsilon);
            grad[i] = - (y / yHat) + ((1 - y) / (1 - yHat));  // dC/da
        }
        return grad;
    }
}
