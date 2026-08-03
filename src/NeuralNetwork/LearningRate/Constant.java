package NeuralNetwork.LearningRate;

public class Constant implements LearningRateInterface {
    @Override
    public double getLearningRate(int epoch, double initialLR) {
        return initialLR;
    }
}
