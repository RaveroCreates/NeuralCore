package in.ravero.neuralcore.layers;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;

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
    }
    public int getNeurons() {
        return neurons;
    }


    /** Explicitly export the last accepted input. Forward propagation never writes a file. */
    public void exportCsv(Path destination) {
        require(destination != null, Code.CONFIGURATION, "Input CSV destination is required");
        require(neuronsValue != null, Code.STATE, "No input is available to export; run a forward pass first");
        try {
            Files.createDirectories(destination.toAbsolutePath().getParent());
            try (BufferedWriter writer = Files.newBufferedWriter(destination)) {
                for (int j = 0; j < neurons; j++) {
                    if (j > 0) writer.write(",");
                    writer.write(Double.toString(neuronsValue[j]));
                }
                writer.newLine();
            }
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot write input CSV: " + destination, e);
        }
    }

    public String toString() {
        return "[InputLayer]\n" +
                "Size: "+ neurons +"\n"+
                "[/InputLayer]";
    }
}
