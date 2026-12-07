package in.ravero.neuralcore.learningrate;

public class Constant implements LearningRateInterface {
    @Override
    public double getLearningRate(int epoch, double initialLR) {
        return initialLR;
    }
}
