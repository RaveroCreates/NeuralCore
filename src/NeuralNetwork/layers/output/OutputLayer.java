package NeuralNetwork.layers.output;

import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.ActivationFunctions.output.ONull;
import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
import NeuralNetwork.ActivationFunctions.output.SoftMax;
import NeuralNetwork.layers.TrainableLayer;
import NeuralNetwork.lossfunction.CrossEntropy;
import NeuralNetwork.lossfunction.LossFunction;

public class OutputLayer extends TrainableLayer implements OutputLayerInterface {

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
        if(!flag)  output = outputActivationFunction.activate(outputBeforeActivation);
        return output;
    }


    public void calculateDelta(double[] expected, LossFunction lossFunction) {
        delta = new double[neurons];

        if (outputActivationFunction instanceof SoftMax) {
            if (lossFunction instanceof CrossEntropy) {
                for (int i = 0; i < neurons; i++) {
                    if(expected[i]>1 || expected[i]<0) throw new RuntimeException("Expected values should be between 0 and 1");
//                    System.out.println("delta i:"+output[i]+"-"+expected[i]);
                    delta[i] = output[i] - expected[i];
                }
//                System.out.println("Hey");
//                System.out.println(Arrays.toString(delta));
            } else {
                throw new IllegalArgumentException("Unsupported loss function for SoftMax output activation.");
            }
        }
        else {
            double[] dc_da = lossFunction.derivative(expected, output);
            double[] da_dz = outputActivationFunction.derivative(outputBeforeActivation,output);
            for (int i = 0; i < neurons; i++) {
                delta[i] = dc_da[i] * da_dz[i];
            }
//            System.out.println(Arrays.toString(dc_da));
//            System.out.println(Arrays.toString(da_dz));
//            System.out.println(Arrays.toString(delta));
    }
    }

    @Override
    public void updateWeights(double learningRate) {
        for(int i=0;i<neurons;i++)
        {
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
                weights[j][i]=weights[j][i]-(learningRate*delta[i]*input[j]);
            }
        }
    }

    @Override
    public void updateBiases(double learningRate) {
        for (int i = 0; i < neurons; i++) {
            bias[i]=bias[i]-learningRate*delta[i];
        }
    }

    public String toString()
    {
        return "[OutputLayer]\n" +
                "Size: "+ neurons +",\n"+
                "ActivationFunction: "+ outputActivationFunction.getClass().getSimpleName() +",\n"+
                "Initializer: "+initializer.toString()+",\n"+
                "[/OutputLayer]";
    }
}
