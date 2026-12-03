package NeuralNetwork.layers.hidden;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.ActivationFunctions.hidden.HiddenActivationFunction;
import NeuralNetwork.layers.TrainableLayer;

public class HiddenLayer extends TrainableLayer implements HiddenLayerInterface {
    private static final long serialVersionUID = 186136077388980714L;

    public final HiddenActivationFunction activationFunction;
    public int layerNumber;
    public int[] layerCounts;


    public HiddenLayer(int prevLength, int size, int nextLength,int[] layerCounts, CompositeInitializer hiddenInitializer, HiddenActivationFunction hiddenActivationFunction, int layerNumber) throws InterruptedException {
        super(prevLength,size,nextLength,hiddenInitializer,"data/Weights/hiddenLayer"+layerNumber+".csv","data/Bias/hiddenLayer"+layerNumber+".csv");
        this.layerNumber=layerNumber;
        this.layerCounts=layerCounts;
        require(hiddenActivationFunction != null && layerCounts != null, Code.CONFIGURATION, "Hidden layer " + layerNumber + " requires activation and layer counts");
        this.activationFunction=hiddenActivationFunction;

    }


    public double[] forward(double[] input) {
        delta = null;
        output = null;
        outputBeforeActivation = null;
        shape(input, prevLayerNumberOfNeurons, "Hidden layer " + layerNumber + " input");
        vector(input, "Hidden layer " + layerNumber + " input");
        try {
        this.input=input;
        output = new double[neurons];
        outputBeforeActivation= new double[neurons];
//        System.out.println("Weights Before Activation Function:");
        for(int i=0;i<neurons;i++)
        {
            double result=0;
            for(int j=0;j<prevLayerNumberOfNeurons;j++)
            {
                result+=input[j]*weights[j][i];
            }
            result+=bias[i];
            outputBeforeActivation[i]=result;
//            System.out.print(result+",");
            try {
                finite(result, "Pre-activation");
                output[i]=activationFunction.activate(outputBeforeActivation[i]);
                finite(output[i], "Activation output");
            } catch (RuntimeException e) {
                throw context(Code.ACTIVATION, activationFunction.getClass().getSimpleName() + " at neuron " + i, e);
            }
        }
//        System.out.println();
        return output;

        } catch (RuntimeException e) {
            output = null; outputBeforeActivation = null;
            throw context(Code.LAYER, "Hidden layer " + layerNumber + " forward failed", e);
        }
    }

    @Override
    public void updateWeights(double learningRate) {
        require(input != null && delta != null, Code.STATE, "Calculate gradients before updating " + "Hidden layer " + layerNumber);
        learningRate(learningRate);
//        System.out.println("Al-1"+Arrays.toString(input));
        for (int i = 0; i < neurons; i++) {
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
//                System.out.println(j+""+i+"="+delta[i]+"*"+input[j]);
                double updated = weights[j][i] - learningRate*delta[i]*input[j];
                if (!Double.isFinite(updated)) finite(updated, "Weight [" + j + "][" + i + "]");
                weights[j][i] = updated;
            }

        }
    }

    @Override
    public void updateBiases(double learningRate) {
        require(input != null && delta != null, Code.STATE, "Calculate gradients before updating " + "Hidden layer " + layerNumber);
        learningRate(learningRate);
        for (int i = 0; i < neurons; i++) {
            double updated = bias[i] - learningRate*delta[i];
            if (!Double.isFinite(updated)) finite(updated, "Bias [" + i + "]");
            bias[i] = updated;
        }
    }

    public void calculateDelta(double[][] nextLayerWeights , double[]  nextLayerDelta)
    {
        delta = null;
        require(output != null && outputBeforeActivation != null, Code.STATE, "Run forward before calculating hidden gradients");
        vector(nextLayerDelta, "Next layer gradient");
        require(nextLayerWeights != null && nextLayerWeights.length == neurons, Code.SHAPE, "Next-layer weight row count must equal " + neurons);
        for (double[] row : nextLayerWeights) shape(row, nextLayerDelta.length, "Next-layer weight row");
        try {
        delta= new double[neurons];

        for (int i = 0; i <neurons; i++) {
            double temp=0;
//            System.out.println("For Neuron "+i);
            for (int j = 0; j < nextLayerDelta.length; j++) {
                temp+=nextLayerWeights[i][j]*nextLayerDelta[j];
//                System.out.println(temp+"="+nextLayerWeights[i][j]+"*"+nextLayerDelta[j]+",");
            }
//            System.out.println();
//            System.out.println("Delta Before Activation:"+temp);
//            System.out.println("z:"+outputBeforeActivation[i]+" a:"+output[i]);
              try {
                  delta[i]=temp* activationFunction.derivative(outputBeforeActivation[i],output[i]);
                  finite(delta[i], "Hidden gradient");
              } catch (RuntimeException e) {
                  throw context(Code.ACTIVATION, activationFunction.getClass().getSimpleName() + " derivative at neuron " + i, e);
              }
//            System.out.println(delta[i]);
//            System.out.println();
        }

        } catch (RuntimeException e) {
            delta = null;
            throw context(Code.LAYER, "Hidden layer " + layerNumber + " gradient failed", e);
        }
    }

    public String toString() {
        return "[HiddenLayer]\n" +
                "Count: "+ layerCounts.length +",\n"+
                "Sizes: "+ java.util.Arrays.toString(layerCounts) +",\n"+
                "CurrentLayerNumber: "+ layerNumber +",\n"+
                "ActivationFunction: "+ activationFunction.getClass().getSimpleName() +",\n"+
                "Initializer: "+initializer.toString()+",\n"+
                "[/HiddenLayer]";
    }
}
