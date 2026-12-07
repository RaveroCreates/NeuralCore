package in.ravero.neuralcore.initializer.bias;

public class Random implements BiasInitializer{
    double[] biases;
    double value;
    public Random(double value){
        this.value=value;
    }

    @Override
    public double[] initBiases(int size) {
        biases= new double[size];
        for (int i = 0; i < size; i++) {
            biases[i]=value;
        }
        return biases;
    }
}
