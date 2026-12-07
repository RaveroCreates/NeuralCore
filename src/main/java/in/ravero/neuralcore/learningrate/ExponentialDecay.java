package in.ravero.neuralcore.learningrate;

public class ExponentialDecay implements LearningRateInterface {
    private final double decayRate;

    public ExponentialDecay(double decayRate) {
        this.decayRate = decayRate;
    }

    @Override
    public double getLearningRate(int epoch, double initialLR) {
        return initialLR * Math.exp(-decayRate * epoch);
    }
}
