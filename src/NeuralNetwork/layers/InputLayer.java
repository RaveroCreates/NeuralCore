package NeuralNetwork.layers;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import java.io.*;

public class InputLayer implements Serializable {
    private static final long serialVersionUID = -4088479823757323490L;
    private int neurons;
    private double[] neuronsValue;

    protected String fileLocation;

    protected File wFile;

    public InputLayer(int size)
    {
        require(size > 0, Code.CONFIGURATION, "Input layer size must be positive");
        this.fileLocation="data/Input/inputLayer.csv";
        this.neurons=size;
    }

    public double[] getNeuronsValue() {
        return neuronsValue;
    }

    public void setNeuronsValue(double[] neuronsValue) {
        shape(neuronsValue, neurons, "Input layer");
        vector(neuronsValue, "Input layer");
        this.neuronsValue = neuronsValue;
        wFile = new File(fileLocation);
        saveWeightsToCSV();
    }
    public int getNeurons() {
        return neurons;
    }


    private void saveWeightsToCSV() {
        try {
            java.nio.file.Files.createDirectories(wFile.toPath().toAbsolutePath().getParent());
            try (BufferedWriter writer = new BufferedWriter(new FileWriter(this.wFile))) {
                for (int j = 0; j < neurons; j++) {  // j → neuron in current layer
                    writer.write(String.valueOf(neuronsValue[j]));
                    writer.write(",");
                }
//            System.out.println("Weights saved to " + wFile);
        }
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot write input CSV: " + wFile, e);
        }
    }

    public String toString() {
        return "[InputLayer]\n" +
                "Size: "+ neurons +"\n"+
                "[/InputLayer]";
    }
}
