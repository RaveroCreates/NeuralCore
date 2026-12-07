package in.ravero.neuralcore.initializer;

import in.ravero.neuralcore.initializer.bias.BiasInitializer;
import in.ravero.neuralcore.initializer.weight.WeightInitializer;

import java.io.Serial;
import java.io.Serializable;
import java.util.Arrays;

public class CompositeInitializer implements Serializable {
    private final WeightInitializer weightInitializer;
    private final BiasInitializer biasInitializer;

    public CompositeInitializer(WeightInitializer w, BiasInitializer b)
    {
        this.weightInitializer=w;
        this.biasInitializer=b;
    }

    public double[][] initializeWeight(int prevLayerNeuron,int size,int CurrentLayerNeuron) throws InterruptedException {
        return weightInitializer.initWeights(prevLayerNeuron,size,CurrentLayerNeuron);
    }

    public double[] initializeBias(int neuron) {
        double[] k=biasInitializer.initBiases(neuron);
        System.out.println(Arrays.toString(k));
        return k;
    }

    public String getWeightInitializerName()
    {
        return weightInitializer.getClass().getSimpleName();
    }

    public String getBiasInitializerName()
    {
        return biasInitializer.getClass().getSimpleName();
    }

     public String toString()
     {
         return "["+weightInitializer.getClass().getSimpleName()+","+biasInitializer.getClass().getSimpleName()+"]";
     }
}
