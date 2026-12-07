package in.ravero.neuralcore.initializer.weight.normal;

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
        System.out.println("Initializing weights with Normal Distribution: mean = " + mean + ", variance = " + variance+",stdDev = " + stdDev);
        Thread.sleep(5000);
        weights= new double[fanIn][size];
        for (int i = 0; i <size; i++) {
            for (int j = 0; j < fanIn; j++) {
                weights[j][i]=mean + (stdDev * random.nextGaussian());
            }
        }
        return weights;
    }
}
