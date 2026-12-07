package in.ravero.neuralcore.initializer.bias;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class Random implements BiasInitializer{
    double[] biases;
    double value;
    public Random(double value){
        this.value=value;
    }

    @Override
    public double[] initBiases(int size) {
        require(size > 0 && Double.isFinite(value), Code.INITIALIZATION, "Invalid bias size or value: " + size + ", " + value);
        biases= new double[size];
        for (int i = 0; i < size; i++) {
            biases[i]=value;
        }
        return biases;
    }
}
