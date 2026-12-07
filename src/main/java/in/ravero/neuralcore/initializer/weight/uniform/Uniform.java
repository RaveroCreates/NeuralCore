package in.ravero.neuralcore.initializer.weight.uniform;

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
        System.out.println(min);
        System.out.println(max);
        try{
            Thread.sleep(5000);
        }catch (InterruptedException e){}

        weights=new double[fanIn][neuron];
        for (int i = 0; i <neuron; i++) {
            for (int j = 0; j < fanIn; j++) {
                weights[j][i]=min+Math.random()*(max-min);
                if(weights[j][i]>max){
                    throw new RuntimeException("Weight initialization exceeded max limit");
                }
                if(weights[j][i]<min){
                    throw new RuntimeException("Weight initialization exceeded min limit");
                }
            }
        }
        return weights;
    }
}
