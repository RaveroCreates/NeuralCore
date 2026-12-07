package in.ravero.neuralcore.layers.hidden;

import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.activation.hidden.HiddenActivationFunction;
import in.ravero.neuralcore.layers.TrainableLayer;

public class HiddenLayer extends TrainableLayer implements HiddenLayerInterface {

    public final HiddenActivationFunction activationFunction;
    public int layerNumber;
    public int[] layerCounts;


    public HiddenLayer(int prevLength, int size, int nextLength,int[] layerCounts, CompositeInitializer hiddenInitializer, HiddenActivationFunction hiddenActivationFunction, int layerNumber) throws InterruptedException {
        super(prevLength,size,nextLength,hiddenInitializer,"data/Weights/hiddenLayer"+layerNumber+".csv","data/Bias/hiddenLayer"+layerNumber+".csv");
        this.layerNumber=layerNumber;
        this.layerCounts=layerCounts;
        this.activationFunction=hiddenActivationFunction;

    }


    public double[] forward(double[] input) {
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
            output[i]=activationFunction.activate(outputBeforeActivation[i]);
        }
//        System.out.println();
        return output;
    }

    @Override
    public void updateWeights(double learningRate) {
//        System.out.println("Al-1"+Arrays.toString(input));
        for (int i = 0; i < neurons; i++) {
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
//                System.out.println(j+""+i+"="+delta[i]+"*"+input[j]);
                weights[j][i]-=learningRate*delta[i]*input[j];
            }

        }
    }

    @Override
    public void updateBiases(double learningRate) {
        for (int i = 0; i < neurons; i++) {
            bias[i]-=learningRate*delta[i];
        }
    }

    public void calculateDelta(double[][] nextLayerWeights , double[]  nextLayerDelta)
    {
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
              delta[i]=temp* activationFunction.derivative(outputBeforeActivation[i],output[i]);
//            System.out.println(delta[i]);
//            System.out.println();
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
