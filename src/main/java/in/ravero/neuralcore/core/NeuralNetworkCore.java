package in.ravero.neuralcore.core;

import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.learningrate.LearningRateInterface;
import in.ravero.neuralcore.activation.hidden.HiddenActivationFunction;
import in.ravero.neuralcore.activation.output.OutputActivationFunction;
import in.ravero.neuralcore.layers.hidden.HiddenLayer;
import in.ravero.neuralcore.layers.InputLayer;
import in.ravero.neuralcore.layers.output.OutputLayer;
import in.ravero.neuralcore.loss.LossFunction;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Arrays;

public class NeuralNetworkCore implements Serializable {

     public InputLayer inputLayer;
     public ArrayList<HiddenLayer> hiddenLayers = new ArrayList<>();
    public OutputLayer outputLayer;
     public LossFunction lossFunction;
     public String[] labels;

    public NeuralNetworkCore(int inputSize, int[] hiddenNeuronsSize, HiddenActivationFunction hiddenActivationFunction,
                             CompositeInitializer hiddenInitializer, int outputSize, OutputActivationFunction outputActivationFunction, CompositeInitializer outputInitializer, LossFunction lossFunction) throws InterruptedException {
        int prevlength=inputSize;
        this.lossFunction=lossFunction;
        inputLayer = new InputLayer(inputSize);

        if(hiddenNeuronsSize!=null) {
            for (int i = 0; i < hiddenNeuronsSize.length; i++) {
                if(i==hiddenNeuronsSize.length-1)
                    hiddenLayers.add(new HiddenLayer(prevlength, hiddenNeuronsSize[i],outputSize,hiddenNeuronsSize,hiddenInitializer, hiddenActivationFunction, i + 1));
                else
                    hiddenLayers.add(new HiddenLayer(prevlength, hiddenNeuronsSize[i],hiddenNeuronsSize[i+1],hiddenNeuronsSize,hiddenInitializer,hiddenActivationFunction, i + 1));
                prevlength = hiddenNeuronsSize[i];
            }
        }
        if(outputSize>prevlength) throw new RuntimeException("Make Sure Length of output Neuron is smaller from previous");
        outputLayer = new OutputLayer(prevlength,outputSize,outputSize,outputInitializer,outputActivationFunction);        // Optional: pass prebuilt output layer

    }

    // Simple forward pass through layers
    public double[] forward(double[] input) {
        inputLayer.setNeuronsValue(input);
        double[] currentOutput = inputLayer.getNeuronsValue();

        for (HiddenLayer hl : hiddenLayers) {
            currentOutput = hl.forward(currentOutput);
//            System.out.println("Output for "+hl.layerNumber+" "+Arrays.toString(currentOutput));
//            System.out.println();
        }

//       System.out.println("Output Layer Output"+Arrays.toString(outputLayer.forward(currentOutput)));
//        System.out.println();
        return outputLayer.forward(currentOutput);
    }

    public int predict(double[] input) {
        double[] output = forward(input);

        double maxIndex=0;
        for(double s:output) maxIndex=Math.max(s,maxIndex);

        return (int)maxIndex;
    }

    // Backward pass: backpropagation
    public void backward(double[] expected,double learningRate) {
        generateDelta(expected);

        outputLayer.updateLayer(learningRate);

        for(int i = hiddenLayers.size() - 1; i >= 0; i--) {
            HiddenLayer currentLayer = hiddenLayers.get(i);
            currentLayer.updateLayer(learningRate);
        }
    }

    public void generateDelta(double[] expected)
    {
        // Calculate delta
        outputLayer.calculateDelta(expected, lossFunction);

        // For hidden layers, backpropagation delta starting from last hidden layer
        double[] nextDelta = outputLayer.getDelta();
        double[][] nextWeights = outputLayer.getWeights();

        for (int i = hiddenLayers.size() - 1; i >= 0; i--) {
            HiddenLayer currentLayer = hiddenLayers.get(i);

            currentLayer.calculateDelta(nextWeights,nextDelta);

            // Prepare for next iteration
            nextDelta = currentLayer.getDelta();
            nextWeights = currentLayer.getWeights();
        }
    }

    public double[] train(double[][] inputs, double[][] targets, int epochs, LearningRateInterface learningRateInterface, double initialLearningRate) {
        double[] loss= new double[epochs];
        if (learningRateInterface instanceof in.ravero.neuralcore.learningrate.PolynomialDecay) {
             ((in.ravero.neuralcore.learningrate.PolynomialDecay) learningRateInterface).maxEpoch=epochs;
        }

        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            double lr= learningRateInterface.getLearningRate(epoch,initialLearningRate);

            // Loop over all training examples
            for (int i = 0; i < inputs.length; i++) {
                double[] input = inputs[i];
                double[] target = targets[i];

                // 1️⃣ Forward propagation
                double[] output = forward(input);

                // 2️⃣ Compute loss for this sample
                totalLoss += lossFunction.loss(output, target);

                // 3️⃣ Backpropagation
                backward(target,lr);
            }
            loss[epoch]=totalLoss / inputs.length;

            System.out.println("Epoch " + (epoch + 1) + ", Loss: " + (totalLoss / inputs.length));
        }
        return loss;
    }

    public String hiddenLayerWeights() {
        StringBuilder sb = new StringBuilder();
        sb.append("[HiddenLayer Weights]\n");
        int layerIndex = 1;
        for (HiddenLayer hiddenLayer : hiddenLayers) {
            double[][] weights = hiddenLayer.getWeights();
            sb.append("[Layer ").append(layerIndex).append("]\n");

            for (double[] row : weights) {
                sb.append(Arrays.toString(row));
                sb.append("\n");
            }

            sb.append("[/Layer").append(layerIndex).append("]\n");
            layerIndex++;
        }
        sb.append("[/HiddenLayer Weights]");

        return sb.toString();
    }

    public String hiddenLayerBiases() {
        StringBuilder sb = new StringBuilder();
        int layerIndex = 1;
        sb.append("[HiddenLayer Biases]\n");
        for (HiddenLayer hiddenLayer : hiddenLayers) {
            double[] biases = hiddenLayer.getBiases();
            sb.append("[Layer ").append(layerIndex).append("]\n");
            sb.append(Arrays.toString(biases)).append("\n");
            sb.append("[/Layer ").append(layerIndex).append("]\n");
            layerIndex++;
        }
        sb.append("[/HiddenLayer Biases]");
        return sb.toString();
    }



    public String outputLayerWeights() {
        StringBuilder sb = new StringBuilder();
        double[][] weights = outputLayer.getWeights();

        sb.append("[OutputLayer Weights]\n");

        for (double[] row : weights) {
            sb.append(Arrays.toString(row));
            sb.append("\n");
        }
        sb.append("[/OutputLayer Weights]");
        return sb.toString();
    }


    public String outputLayerBiases() {
        StringBuilder sb= new StringBuilder();
        double[] biases = outputLayer.getBiases();
        sb.append("[OutputLayer Biases]\n");
        sb.append(Arrays.toString(biases)); // Remove last comma and space
        sb.append("\n[/OutputLayer Biases]");
        return sb.toString();
    }

    public String toString()
    {
        return  inputLayer.toString() +"\n"+
                hiddenLayers.getFirst().toString()+"\n"+
                outputLayer.toString()+"\n"+
                "[LossFunction]\n"+
                "LossFunction: "+lossFunction.getClass().getSimpleName()+",\n"+
                "[/LossFunction]";

    }

    public void setLabels(String[] labels) {
        this.labels = labels;
    }
}
