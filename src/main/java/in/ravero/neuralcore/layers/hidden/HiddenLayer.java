package in.ravero.neuralcore.layers.hidden;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.activation.hidden.HiddenActivationFunction;
import in.ravero.neuralcore.layers.TrainableLayer;

public class HiddenLayer extends TrainableLayer implements HiddenLayerInterface {
    private static final long serialVersionUID = 186136077388980714L;

    // Transient so the existing serialized parameter/state layout stays intact.
    private transient HiddenLayerCalculation sequentialCalculation;

    int calculationInputSize() { return prevLayerNumberOfNeurons; }

    private HiddenLayerCalculation sequentialCalculation() {
        if (sequentialCalculation == null) {
            sequentialCalculation = new HiddenLayerCalculation(this);
        }
        sequentialCalculation.restoreState(input, outputBeforeActivation, output, delta);
        return sequentialCalculation;
    }

    private void copyCalculationState(HiddenLayerCalculation calculation) {
        input = calculation.getInput();
        outputBeforeActivation = calculation.getOutputBeforeActivation();
        output = calculation.getOutput();
        delta = calculation.getDelta();
    }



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
        HiddenLayerCalculation calculation = sequentialCalculation();
        try {
            return calculation.forward(input);
        } finally {
            copyCalculationState(calculation);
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

    public void calculateDelta(double[][] nextLayerWeights, double[] nextLayerDelta) {
        HiddenLayerCalculation calculation = sequentialCalculation();
        try {
            calculation.calculateDelta(nextLayerWeights, nextLayerDelta);
        } finally {
            copyCalculationState(calculation);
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
