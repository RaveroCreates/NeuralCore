package in.ravero.neuralcore.initializer.weight.uniform;

public class HeInitialization extends Uniform{
    @Override
    public double[][] initWeights(int fanIn, int size, int fanOut) {
        this.min = -Math.sqrt(6.0 / fanIn);
        this.max = Math.sqrt(6.0 / fanIn);
        return super.initWeights(fanIn, size, fanOut);
    }
}
