package in.ravero.neuralcore.initializer.weight.normal;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import in.ravero.neuralcore.initializer.weight.WeightInitializer;
import java.util.Random;

public class Normal implements WeightInitializer {

    double [][] weights;
    double mean;
    double variance;
    double stdDev;
    Random random;

    protected Normal(){

    }
    public Normal(double mean, double variance) {
        this.mean = mean;
        this.variance = variance;
        this.stdDev = Math.sqrt(variance);
        this.random = new Random();
    }

    @Override
    public double[][] initWeights(int fanIn, int size, int fanOut) throws InterruptedException {
        require(fanIn > 0 && size > 0 && Double.isFinite(mean) && Double.isFinite(variance) && variance >= 0 && random != null, Code.INITIALIZATION, "Invalid normal initializer dimensions, mean or variance: " + mean + ", " + variance);
        if (Thread.currentThread().isInterrupted())
            throw error(Code.INTERRUPTED, "Normal weight initialization interrupted");
        weights= new double[fanIn][size];
        for (int i = 0; i <size; i++) {
            if (Thread.currentThread().isInterrupted())
                throw error(Code.INTERRUPTED, "Normal weight initialization interrupted");
            for (int j = 0; j < fanIn; j++) {
                weights[j][i]=mean + (stdDev * random.nextGaussian());
            }
        }
        return weights;
    }
}
