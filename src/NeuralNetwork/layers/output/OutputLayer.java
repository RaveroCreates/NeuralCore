package NeuralNetwork.layers.output;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.ActivationFunctions.output.ONull;
import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
import NeuralNetwork.ActivationFunctions.output.SoftMax;
import NeuralNetwork.layers.TrainableLayer;
import NeuralNetwork.lossfunction.CrossEntropy;
import NeuralNetwork.lossfunction.LossFunction;

public class OutputLayer extends TrainableLayer implements OutputLayerInterface {
    private static final long serialVersionUID = -8411493336662987187L;

    private final OutputActivationFunction outputActivationFunction;

    // Constructor with random weights and biases
    public OutputLayer(int prevLength, int size, int nextLength, CompositeInitializer outputInitializer,OutputActivationFunction outputActivationFunction) throws InterruptedException {

       super(prevLength,size,nextLength,outputInitializer,"data/Weights/outputLayer.csv","data/Bias/outputLayer.csv");
       this.outputActivationFunction = outputActivationFunction == null
               ? new ONull()
               : outputActivationFunction;
    }

    // Predict class index and probability
    public double[] predict(double[] input) {
        double[] probability = forward(input);
        double maxProbability = -Double.MAX_VALUE;
        int index = -1;

        for (int i = 0; i < probability.length; i++) {
            if (maxProbability < probability[i]) {
                maxProbability = probability[i];
                index = i;
            }
        }

        if (outputActivationFunction instanceof SoftMax) {
            return new double[]{index, maxProbability * 100};
        }
        return new double[]{index, maxProbability};
    }

    // Forward pass (returns activated outputs)
    public double[] forward(double[] input) {
        delta = null;
        output = null;
        outputBeforeActivation = null;
        shape(input, prevLayerNumberOfNeurons, "Output layer" + " input");
        vector(input, "Output layer" + " input");
        try {

        boolean flag=outputActivationFunction==null;
        this.input = input;
        output = new double[neurons];
        outputBeforeActivation= new double[neurons];
//        System.out.println();
//        System.out.println("z:");
        for (int i = 0; i < neurons; i++) {
            double result = 0;
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
                result += input[j] * weights[j][i];
            }
            result += bias[i];
            outputBeforeActivation[i] = result;
//            System.out.print(result+",");
            if(flag) output[i]=outputBeforeActivation[i];
        }
//        System.out.println();
        try {
            vector(outputBeforeActivation, "Output logits");
            if(!flag) output = outputActivationFunction.activate(outputBeforeActivation);
            shape(output, neurons, "Activation result");
            vector(output, "Activation result");
        } catch (RuntimeException e) {
            throw context(Code.ACTIVATION, "Output activation failed: " + (flag ? "identity" : outputActivationFunction.getClass().getSimpleName()), e);
        }
        return output;

        } catch (RuntimeException e) {
            output = null; outputBeforeActivation = null;
            throw context(Code.LAYER, "Output layer" + " forward failed", e);
        }
    }


    public void calculateDelta(double[] expected, LossFunction lossFunction) {
        delta = null;
        require(output != null && outputBeforeActivation != null, Code.STATE, "Run forward before calculating output gradients");
        shape(expected, neurons, "Output target");
        vector(expected, "Output target");
        require(lossFunction != null, Code.CONFIGURATION, "Loss function is required");
        try {
        delta = new double[neurons];

        if (outputActivationFunction instanceof SoftMax) {
            if (lossFunction instanceof CrossEntropy) {
                double targetSum = 0.0;
                for (double target : expected) targetSum += target;
                require(Math.abs(targetSum - 1.0) <= 1e-9, Code.LOSS, "Softmax + CrossEntropy targets must sum to 1; got " + targetSum);
                for (int i = 0; i < neurons; i++) {
                    if(expected[i]>1 || expected[i]<0) throw error(Code.LOSS, "Softmax target at index " + i + " must be between 0 and 1");
//                    System.out.println("delta i:"+output[i]+"-"+expected[i]);
                    delta[i] = output[i] - expected[i];
                }
//                System.out.println("Hey");
//                System.out.println(Arrays.toString(delta));
            } else {
                throw error(Code.CONFIGURATION, "SoftMax currently supports CrossEntropy only; received " + lossFunction.getClass().getSimpleName());
            }
        }
        else {
            double[] dc_da, da_dz;
            try {
                dc_da = lossFunction.derivative(expected, output);
                shape(dc_da, neurons, "Loss derivative");
                vector(dc_da, "Loss derivative");
            } catch (RuntimeException e) {
                throw context(Code.LOSS, lossFunction.getClass().getSimpleName() + " derivative failed", e);
            }
            try {
                da_dz = (outputActivationFunction == null ? new ONull() : outputActivationFunction).derivative(outputBeforeActivation,output);
                shape(da_dz, neurons, "Activation derivative");
                vector(da_dz, "Activation derivative");
            } catch (RuntimeException e) {
                throw context(Code.ACTIVATION, "Output activation derivative failed", e);
            }
            for (int i = 0; i < neurons; i++) {
                delta[i] = dc_da[i] * da_dz[i];
                finite(delta[i], "Output gradient");
            }
//            System.out.println(Arrays.toString(dc_da));
//            System.out.println(Arrays.toString(da_dz));
//            System.out.println(Arrays.toString(delta));
    }

        } catch (RuntimeException e) {
            delta = null;
            throw context(Code.LAYER, "Output layer gradient failed", e);
        }
    }

    @Override
    public void updateWeights(double learningRate) {
        require(input != null && delta != null, Code.STATE, "Calculate gradients before updating " + "Output layer");
        learningRate(learningRate);
        for(int i=0;i<neurons;i++)
        {
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
                double updated = weights[j][i] - (learningRate*delta[i]*input[j]);
                if (!Double.isFinite(updated)) finite(updated, "Weight [" + j + "][" + i + "]");
                weights[j][i] = updated;
            }
        }
    }

    @Override
    public void updateBiases(double learningRate) {
        require(input != null && delta != null, Code.STATE, "Calculate gradients before updating " + "Output layer");
        learningRate(learningRate);
        for (int i = 0; i < neurons; i++) {
            double updated = bias[i] - learningRate*delta[i];
            if (!Double.isFinite(updated)) finite(updated, "Bias [" + i + "]");
            bias[i] = updated;
        }
    }

    public String toString()
    {
        return "[OutputLayer]\n" +
                "Size: "+ neurons +",\n"+
                "ActivationFunction: "+ (outputActivationFunction == null ? "ONull" : outputActivationFunction.getClass().getSimpleName()) +",\n"+
                "Initializer: "+initializer.toString()+",\n"+
                "[/OutputLayer]";
    }
}
