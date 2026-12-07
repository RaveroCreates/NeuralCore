package in.ravero.neuralcore.learningrate;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class ExponentialDecay implements LearningRateInterface {
    private final double decayRate;

    public ExponentialDecay(double decayRate) {
        require(Double.isFinite(decayRate), Code.LEARNING_RATE, "ExponentialDecay decayRate must be finite");
        this.decayRate = decayRate;
    }

    @Override
    public double getLearningRate(int epoch, double initialLR) {
        require(epoch >= 0, Code.LEARNING_RATE, "Epoch must be nonnegative, got " + epoch);
        learningRate(initialLR);
        double rate = initialLR * Math.exp(-decayRate * epoch);
        learningRate(rate);
        return rate;
    }
}
