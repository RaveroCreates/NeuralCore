package in.ravero.neuralcore.layers.hidden;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

/**
 * Independent forward and delta state for one hidden layer.
 * Reads the original parameters; never initializes or updates them.
 * Each concurrent computation must own its calculation object. Shared
 * parameters must stay unchanged, and activation/loss implementations must be
 * thread-safe if shared. Input is referenced, not copied. Do not mutate input
 * or result arrays while the calculation uses them.
 */
public final class HiddenLayerCalculation {
    private final HiddenLayer layer;
    private double[] input;
    private double[] outputBeforeActivation;
    private double[] output;
    private double[] delta;

    public HiddenLayerCalculation(HiddenLayer layer) {
        require(layer != null, Code.CONFIGURATION, "Hidden layer is required");
        this.layer = layer;
    }

    public double[] getInput() { return input; }
    public double[] getOutputBeforeActivation() { return outputBeforeActivation; }
    public double[] getOutput() { return output; }
    public double[] getDelta() { return delta; }

    // Restore references for the legacy sequential API and serialized models.
    void restoreState(double[] input, double[] z, double[] output, double[] delta) {
        this.input = input;
        this.outputBeforeActivation = z;
        this.output = output;
        this.delta = delta;
    }

    public double[] forward(double[] input) {
        int neurons = layer.getSize();
        int prevLayerNumberOfNeurons = layer.calculationInputSize();
        double[][] weights = layer.weights;
        double[] bias = layer.bias;
        var activationFunction = layer.activationFunction;
        int layerNumber = layer.layerNumber;
        delta = null;
        output = null;
        outputBeforeActivation = null;
        shape(input, prevLayerNumberOfNeurons, "Hidden layer " + layerNumber + " input");
        vector(input, "Hidden layer " + layerNumber + " input");
        try {
        this.input=input;
        output = new double[neurons];
        outputBeforeActivation= new double[neurons];
        for(int i=0;i<neurons;i++)
        {
            double result=0;
            for(int j=0;j<prevLayerNumberOfNeurons;j++)
            {
                result+=input[j]*weights[j][i];
            }
            result+=bias[i];
            outputBeforeActivation[i]=result;
            try {
                finite(result, "Pre-activation");
                output[i]=activationFunction.activate(outputBeforeActivation[i]);
                finite(output[i], "Activation output");
            } catch (RuntimeException e) {
                throw context(Code.ACTIVATION, activationFunction.getClass().getSimpleName() + " at neuron " + i, e);
            }
        }
        return output;

        } catch (RuntimeException e) {
            output = null; outputBeforeActivation = null;
            throw context(Code.LAYER, "Hidden layer " + layerNumber + " forward failed", e);
        }
    }

    public void calculateDelta(double[][] nextLayerWeights , double[]  nextLayerDelta)
    {
        int neurons = layer.getSize();
        var activationFunction = layer.activationFunction;
        int layerNumber = layer.layerNumber;
        delta = null;
        require(output != null && outputBeforeActivation != null, Code.STATE, "Run forward before calculating hidden gradients");
        vector(nextLayerDelta, "Next layer gradient");
        require(nextLayerWeights != null && nextLayerWeights.length == neurons, Code.SHAPE, "Next-layer weight row count must equal " + neurons);
        for (double[] row : nextLayerWeights) shape(row, nextLayerDelta.length, "Next-layer weight row");
        try {
        delta= new double[neurons];

        for (int i = 0; i <neurons; i++) {
            double temp=0;
            for (int j = 0; j < nextLayerDelta.length; j++) {
                temp+=nextLayerWeights[i][j]*nextLayerDelta[j];
            }
              try {
                  delta[i]=temp* activationFunction.derivative(outputBeforeActivation[i],output[i]);
                  finite(delta[i], "Hidden gradient");
              } catch (RuntimeException e) {
                  throw context(Code.ACTIVATION, activationFunction.getClass().getSimpleName() + " derivative at neuron " + i, e);
              }
        }

        } catch (RuntimeException e) {
            delta = null;
            throw context(Code.LAYER, "Hidden layer " + layerNumber + " gradient failed", e);
        }
    }
}
