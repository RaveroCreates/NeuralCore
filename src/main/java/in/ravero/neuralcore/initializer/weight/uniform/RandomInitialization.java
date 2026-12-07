package in.ravero.neuralcore.initializer.weight.uniform;

public class RandomInitialization extends Uniform{
    @Override
    public double[][] initWeights(int fanIn, int size, int fanOut) {
        this.min = -1.0;
        this.max = 1.0;
        return super.initWeights(fanIn, size, fanOut);
    }
}
