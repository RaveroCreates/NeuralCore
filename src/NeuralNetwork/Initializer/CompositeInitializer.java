package NeuralNetwork.Initializer;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.Bias.BiasInitializer;
import NeuralNetwork.Initializer.Weight.WeightInitializer;

import java.io.Serial;
import java.io.Serializable;
import java.util.Arrays;

public class CompositeInitializer implements Serializable {
    private static final long serialVersionUID = 3939915435361135072L;
    private final WeightInitializer weightInitializer;
    private final BiasInitializer biasInitializer;

    public CompositeInitializer(WeightInitializer w, BiasInitializer b)
    {
        require(w != null && b != null, Code.CONFIGURATION, "Weight and bias initializers are required");
        this.weightInitializer=w;
        this.biasInitializer=b;
    }

    public double[][] initializeWeight(int prevLayerNeuron,int size,int CurrentLayerNeuron) throws InterruptedException {
        require(prevLayerNeuron > 0 && size > 0 && CurrentLayerNeuron > 0, Code.CONFIGURATION, "Initializer dimensions must be positive");
        try {
            double[][] weights = weightInitializer.initWeights(prevLayerNeuron,size,CurrentLayerNeuron);
            require(weights != null && weights.length == prevLayerNeuron, Code.SHAPE, "Weight initializer must return " + prevLayerNeuron + " rows");
            for (int i = 0; i < weights.length; i++) {
                shape(weights[i], size, "Weight row " + i);
                vector(weights[i], "Weight row " + i);
            }
            return weights;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw e;
        } catch (RuntimeException e) {
            throw context(Code.INITIALIZATION, getWeightInitializerName() + " failed for " + prevLayerNeuron + " x " + size, e);
        }
    }

    public double[] initializeBias(int neuron) {
        require(neuron > 0, Code.CONFIGURATION, "Bias count must be positive");
        try {
        double[] k=biasInitializer.initBiases(neuron);
        shape(k, neuron, "Bias initializer result");
        vector(k, "Bias initializer result");
        System.out.println(Arrays.toString(k));
        return k;

        } catch (RuntimeException e) {
            throw context(Code.INITIALIZATION, getBiasInitializerName() + " failed for size " + neuron, e);
        }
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
