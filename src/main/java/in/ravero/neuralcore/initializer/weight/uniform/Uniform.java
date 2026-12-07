package in.ravero.neuralcore.initializer.weight.uniform;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import in.ravero.neuralcore.initializer.weight.WeightInitializer;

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
        if (Thread.currentThread().isInterrupted())
            throw error(Code.INTERRUPTED, "Uniform weight initialization interrupted");

        weights=new double[fanIn][neuron];
        for (int i = 0; i <neuron; i++) {
            if (Thread.currentThread().isInterrupted())
                throw error(Code.INTERRUPTED, "Uniform weight initialization interrupted");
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
