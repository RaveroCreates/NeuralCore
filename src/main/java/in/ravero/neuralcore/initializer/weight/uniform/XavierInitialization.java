package in.ravero.neuralcore.initializer.weight.uniform;

public class XavierInitialization extends Uniform{

    @Override
    public double[][] initWeights(int fanIn, int size, int fanOut) {
        this.min = -Math.sqrt(6.0 / ((double) fanIn + size));
        this.max = Math.sqrt(6.0 / ((double) fanIn + size));
        return super.initWeights(fanIn, size, fanOut);
    }
}
