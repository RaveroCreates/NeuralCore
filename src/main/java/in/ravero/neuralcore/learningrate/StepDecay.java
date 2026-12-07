package in.ravero.neuralcore.learningrate;

public class StepDecay implements LearningRateInterface {
    private final int stepSize;
    private final double factor;

    public StepDecay(int stepSize, double factor) {
        this.stepSize = stepSize;
        this.factor = factor;
    }

    @Override
    public double getLearningRate(int epoch, double initialLR) {
        int steps = epoch / stepSize; // Integer division so automatically floors
        return initialLR * Math.pow(factor, steps);
    }
}
