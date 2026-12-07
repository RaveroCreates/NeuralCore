package in.ravero.neuralcore.initializer.weight.normal;

public class RandomNormalInitialization extends Normal {
    @Override
    public double[][] initWeights(int fanIn, int size, int fanOut) throws InterruptedException {
        this.mean = 0.0;
        this.variance=1.0;
        this.stdDev = Math.sqrt(1.0);
        this.random = new java.util.Random();
        return super.initWeights(fanIn, size, fanOut);
    }
}
