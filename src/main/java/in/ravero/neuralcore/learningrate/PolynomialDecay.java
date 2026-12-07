package in.ravero.neuralcore.learningrate;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class PolynomialDecay implements LearningRateInterface {

    public int maxEpoch =1000;
    double power;

    public PolynomialDecay(double power) {
        require(Double.isFinite(power), Code.LEARNING_RATE, "PolynomialDecay power must be finite");
        this.power = power;
    }

    @Override
    public double getLearningRate(int epoch, double initialLR) {
        require(epoch >= 0, Code.LEARNING_RATE, "Epoch must be nonnegative, got " + epoch);
        learningRate(initialLR);
        require(maxEpoch > 0, Code.LEARNING_RATE, "PolynomialDecay maxEpoch must be positive");
        if (epoch >= maxEpoch) return 0;
        double factor = 1.0 - ((double) epoch / maxEpoch);
        double rate = initialLR * Math.pow(factor, power);
        learningRate(rate);
        return rate;
    }
}
