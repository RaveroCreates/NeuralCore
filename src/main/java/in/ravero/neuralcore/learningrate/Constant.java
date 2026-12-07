package in.ravero.neuralcore.learningrate;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class Constant implements LearningRateInterface {
    @Override
    public double getLearningRate(int epoch, double initialLR) {
        require(epoch >= 0, Code.LEARNING_RATE, "Epoch must be nonnegative, got " + epoch);
        learningRate(initialLR);
        double rate = initialLR;
        learningRate(rate);
        return rate;
    }
}
