package NeuralNetwork.Initializer.Weight.Uniform;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.Weight.WeightInitializer;

public  class Uniform implements WeightInitializer {
    double [][] weights;
    double min;
    double max;

    protected Uniform(){

    }
    public Uniform(double min, double max) {
        this.min = min;
        this.max = max;
    }
    @Override
    public double[][] initWeights(int fanIn,int neuron, int fanOut) {
        require(fanIn > 0 && neuron > 0 && Double.isFinite(min) && Double.isFinite(max) && min <= max, Code.INITIALIZATION, "Invalid uniform initializer dimensions or range: [" + min + ", " + max + "]");
        System.out.println(min);
        System.out.println(max);
        try{
            Thread.sleep(5000);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw context(Code.INTERRUPTED, "Uniform weight initialization interrupted", e);
        }

        weights=new double[fanIn][neuron];
        for (int i = 0; i <neuron; i++) {
            for (int j = 0; j < fanIn; j++) {
                weights[j][i]=min+Math.random()*(max-min);
                if(weights[j][i]>max){
                    throw error(Code.INITIALIZATION, "Weight initialization exceeded max limit");
                }
                if(weights[j][i]<min){
                    throw error(Code.INITIALIZATION, "Weight initialization exceeded min limit");
                }
            }
        }
        return weights;
    }
}
