package in.ravero.neuralcore.learningrate;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class StepDecay implements LearningRateInterface {
    private final int stepSize;
    private final double factor;

    public StepDecay(int stepSize, double factor) {
        require(stepSize > 0 && Double.isFinite(factor) && factor >= 0, Code.LEARNING_RATE, "StepDecay requires positive step size and finite nonnegative factor");
        this.stepSize = stepSize;
        this.factor = factor;
    }

    @Override
    public double getLearningRate(int epoch, double initialLR) {
        require(epoch >= 0, Code.LEARNING_RATE, "Epoch must be nonnegative, got " + epoch);
        learningRate(initialLR);
        int steps = epoch / stepSize; // Integer division so automatically floors
        double rate = initialLR * Math.pow(factor, steps);
        learningRate(rate);
        return rate;
    }
}
