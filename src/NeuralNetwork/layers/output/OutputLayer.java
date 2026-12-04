package NeuralNetwork.layers.output;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.ActivationFunctions.output.ONull;
import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
import NeuralNetwork.ActivationFunctions.output.SoftMax;
import NeuralNetwork.layers.TrainableLayer;
import NeuralNetwork.lossfunction.LossFunction;

public class OutputLayer extends TrainableLayer implements OutputLayerInterface {
    private static final long serialVersionUID = -8411493336662987187L;

    // Transient so the existing serialized parameter/state layout stays intact.
    private transient OutputLayerCalculation sequentialCalculation;

    int calculationInputSize() { return prevLayerNumberOfNeurons; }
    OutputActivationFunction calculationActivation() { return outputActivationFunction; }
    public OutputActivationFunction getActivation() { return calculationActivation(); }

    private OutputLayerCalculation sequentialCalculation() {
        if (sequentialCalculation == null) {
            sequentialCalculation = new OutputLayerCalculation(this);
        }
        sequentialCalculation.restoreState(input, outputBeforeActivation, output, delta);
        return sequentialCalculation;
    }

    private void copyCalculationState(OutputLayerCalculation calculation) {
        input = calculation.getInput();
        outputBeforeActivation = calculation.getOutputBeforeActivation();
        output = calculation.getOutput();
        delta = calculation.getDelta();
    }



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
        OutputLayerCalculation calculation = sequentialCalculation();
        try {
            return calculation.forward(input);
        } finally {
            copyCalculationState(calculation);
        }
    }


    public void calculateDelta(double[] expected, LossFunction lossFunction) {
        OutputLayerCalculation calculation = sequentialCalculation();
        try {
            calculation.calculateDelta(expected, lossFunction);
        } finally {
            copyCalculationState(calculation);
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
