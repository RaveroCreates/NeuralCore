package in.ravero.neuralcore.learningrate;

public class PolynomialDecay implements LearningRateInterface {

    public int maxEpoch =1000;
    double power;

    public PolynomialDecay(double power) {
        this.power = power;
    }

    @Override
    public double getLearningRate(int epoch, double initialLR) {
        if (epoch >= maxEpoch) return 0;
        double factor = 1.0 - ((double) epoch / maxEpoch);
        return initialLR * Math.pow(factor, power);
    }
}
