package in.ravero.neuralcore.layers.output;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;
import in.ravero.neuralcore.activation.output.ONull;
import in.ravero.neuralcore.activation.output.SoftMax;
import in.ravero.neuralcore.loss.CrossEntropy;
import in.ravero.neuralcore.loss.LossFunction;

/**
 * Independent forward and delta state for one output layer.
 * Reads the original parameters; never initializes or updates them.
 * Each concurrent computation must own its calculation object. Shared
 * parameters must stay unchanged, and activation/loss implementations must be
 * thread-safe if shared. Input is referenced, not copied. Do not mutate input
 * or result arrays while the calculation uses them.
 */
public final class OutputLayerCalculation {
    private final OutputLayer layer;
    private double[] input;
    private double[] outputBeforeActivation;
    private double[] output;
    private double[] delta;

    public OutputLayerCalculation(OutputLayer layer) {
        require(layer != null, Code.CONFIGURATION, "Output layer is required");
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
        var outputActivationFunction = layer.calculationActivation();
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
        for (int i = 0; i < neurons; i++) {
            double result = 0;
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
                result += input[j] * weights[j][i];
            }
            result += bias[i];
            outputBeforeActivation[i] = result;
            if(flag) output[i]=outputBeforeActivation[i];
        }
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
        int neurons = layer.getSize();
        var outputActivationFunction = layer.calculationActivation();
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
                    delta[i] = output[i] - expected[i];
                }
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
    }

        } catch (RuntimeException e) {
            delta = null;
            throw context(Code.LAYER, "Output layer gradient failed", e);
        }
    }
}
