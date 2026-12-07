package in.ravero.neuralcore.initializer.weight.normal;

public class XavierNormalInitialization extends Normal {

    @Override
    public double[][] initWeights(int fanIn, int size, int fanOut) throws InterruptedException {
        this.mean = 0.0;
        this.variance= 2.0 / ((double) fanIn + size);
        this.stdDev = Math.sqrt(2.0 / ((double) fanIn + size));
        this.random = new java.util.Random();
        return super.initWeights(fanIn, size, fanOut);
    }
}
