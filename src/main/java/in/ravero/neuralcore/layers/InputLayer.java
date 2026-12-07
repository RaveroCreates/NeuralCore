package in.ravero.neuralcore.layers;

import java.io.*;

public class InputLayer implements Serializable {
    private int neurons;
    private double[] neuronsValue;

    protected String fileLocation;

    protected File wFile;

    public InputLayer(int size)
    {
        this.fileLocation="data/Input/inputLayer.csv";
        this.neurons=size;
    }

    public double[] getNeuronsValue() {
        return neuronsValue;
    }

    public void setNeuronsValue(double[] neuronsValue) {
        neurons = neuronsValue.length;
        this.neuronsValue = neuronsValue;
        wFile = new File(fileLocation);
        saveWeightsToCSV();
    }
    public int getNeurons() {
        return neurons;
    }


    private void saveWeightsToCSV() {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(this.wFile))) {
                for (int j = 0; j < neurons; j++) {  // j → neuron in current layer
                    writer.write(String.valueOf(neuronsValue[j]));
                    writer.write(",");
                }
//            System.out.println("Weights saved to " + wFile);
        } catch (IOException e) {
            System.err.println("Error: " + e.getMessage());
        }
    }

    public String toString() {
        return "[InputLayer]\n" +
                "Size: "+ neurons +"\n"+
                "[/InputLayer]";
    }
}
