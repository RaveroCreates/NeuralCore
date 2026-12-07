package in.ravero.neuralcore.layers;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import in.ravero.neuralcore.initializer.CompositeInitializer;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;

public abstract class TrainableLayer implements Serializable {
    private static final long serialVersionUID = 8214649542039299175L;
    protected int neurons;
    protected int prevLayerNumberOfNeurons;
    protected int nextLayerNumberOfNeurons;

    public CompositeInitializer initializer;
    public double[][] weights;
    public  double[] bias;

    protected double[] input; //a^L-1
    protected double[] outputBeforeActivation; //z^L
    protected double[] output; // a^L
    protected double[] delta; // dc/da * da/dz

    protected String weightsFileLocation;
    protected String biasFileLocation;

    protected File wFile;
    protected File bFile;


    public TrainableLayer(int prev, int size,int next,CompositeInitializer initializer,String weightsFileLocation,String biasFileLocation) throws InterruptedException {
        require(prev > 0 && size > 0 && next > 0 && initializer != null, Code.CONFIGURATION, "Invalid trainable layer dimensions or missing initializer: " + weightsFileLocation);

        this.prevLayerNumberOfNeurons = prev;
        this.neurons = size;
        this.nextLayerNumberOfNeurons = next;

        this.initializer=initializer;

        this.weightsFileLocation = weightsFileLocation;
        this.biasFileLocation = biasFileLocation;


        this.wFile = new File(weightsFileLocation);
        this.bFile = new File(biasFileLocation);

        AssignWeightsAndBias();

    }

    public void AssignWeightsAndBias() throws InterruptedException {

        try {
        weights=initializer.initializeWeight(prevLayerNumberOfNeurons,neurons,nextLayerNumberOfNeurons);
        bias=initializer.initializeBias(neurons);

        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw context(Code.INTERRUPTED, "Initialization interrupted: " + weightsFileLocation, e);
        } catch (RuntimeException e) {
            throw context(Code.INITIALIZATION, "Layer " + weightsFileLocation + " initialization failed", e);
        }
    }

    private double[] loadBiasFromCSV() {
        double[] bias = new double[neurons];
        try (BufferedReader reader = new BufferedReader(new FileReader(this.bFile))) {
            String line = reader.readLine();  // Read the first (and only) line
            require(line != null, Code.PERSISTENCE, "Empty bias CSV: " + bFile);
            if (line != null) {
                String[] parts = line.split(",");
                require(parts.length == neurons, Code.PERSISTENCE, "Wrong column count in bias CSV: " + bFile);
                for (int i = 0; i < neurons && i < parts.length; i++) {
                    bias[i] = Double.parseDouble(parts[i]);
                    finite(bias[i], "Bias CSV value");
                }
            }
            require(reader.readLine() == null, Code.PERSISTENCE, "Too many rows in bias CSV: " + bFile);
        } catch (IOException e) {
            throw context(Code.PERSISTENCE, "Cannot read bias CSV: " + bFile, e);
        } catch (NumberFormatException e) {
            throw context(Code.PERSISTENCE, "Invalid number in bias CSV: " + bFile, e);
        }
        return bias;
    }


    private double[][] loadWeightsFromCSV() {
        double[][] weights = new double[prevLayerNumberOfNeurons][neurons];
        try (BufferedReader reader = new BufferedReader(new FileReader(this.wFile))) {
            String line;
            int i = 0;
            while ((line = reader.readLine()) != null) {
                require(i < prevLayerNumberOfNeurons, Code.PERSISTENCE, "Too many rows in weight CSV: " + wFile);
                String[] parts = line.split(",");
                require(parts.length == neurons, Code.PERSISTENCE, "Wrong column count in weight CSV: " + wFile);
                for (int j = 0; j < neurons && j < parts.length; j++) {
                    weights[i][j] = Double.parseDouble(parts[j].trim());
                    finite(weights[i][j], "Weight CSV value");
                }
                i++;
            }
            if (i < prevLayerNumberOfNeurons) {
                throw error(Code.PERSISTENCE, "Too few rows in weight CSV: " + wFile);
            }
        } catch (IOException e) {
            throw context(Code.PERSISTENCE, "Cannot read weight CSV: " + wFile, e);
        } catch (NumberFormatException e) {
            throw context(Code.PERSISTENCE, "Invalid number in weight CSV: " + wFile, e);
        }
        return weights;
    }


    /** Export current in-memory parameters on demand, not during training. */
    public void exportCsv(Path weightsDestination, Path biasDestination) {
        require(weightsDestination != null && biasDestination != null,
                Code.CONFIGURATION, "Weight and bias CSV destinations are required");
        writeWeightsCsv(weightsDestination);
        writeBiasCsv(biasDestination);
    }

    // Retain the existing protected helpers for subclasses that explicitly request exports.
    protected void saveBiasToCSV() {
        writeBiasCsv(bFile.toPath());
    }

    protected void saveWeightsToCSV() {
        writeWeightsCsv(wFile.toPath());
    }

    private void writeBiasCsv(Path destination) {
        try {
            Files.createDirectories(destination.toAbsolutePath().getParent());
            try (BufferedWriter writer = Files.newBufferedWriter(destination)) {
                for (int i = 0; i < neurons; i++) {
                    if (i > 0) writer.write(",");
                    writer.write(Double.toString(bias[i]));
                }
                writer.newLine();
            }
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot write bias CSV: " + destination, e);
        }
    }

    private void writeWeightsCsv(Path destination) {
        try {
            Files.createDirectories(destination.toAbsolutePath().getParent());
            try (BufferedWriter writer = Files.newBufferedWriter(destination)) {
                for (int i = 0; i < prevLayerNumberOfNeurons; i++) {
                    for (int j = 0; j < neurons; j++) {
                        if (j > 0) writer.write(",");
                        writer.write(Double.toString(weights[i][j]));
                    }
                    writer.newLine();
                }
            }
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot write weight CSV: " + destination, e);
        }
    }


    public void updateLayer(double learningRate)
    {
        require(input != null && delta != null, Code.STATE, "Calculate gradients before updating " + weightsFileLocation);
        learningRate(learningRate);
        try {
        this.updateWeights(learningRate);
        this.updateBiases(learningRate);

        } catch (RuntimeException e) {
            throw context(Code.LAYER, "Parameter update failed: " + weightsFileLocation, e);
        }
    }


    /**
     * Apply the mean gradient of a batch using retained layer inputs and deltas.
     * No full gradient matrix is allocated. Inputs and deltas must stay unchanged
     * during this call. As with the legacy update, a numerical failure during
     * parameter writes can leave a partial update.
     */
    public void updateLayer(double[][] inputs, double[][] deltas, double learningRate) {
        require(inputs != null && deltas != null && inputs.length > 0
                && inputs.length == deltas.length, Code.SHAPE,
                "Batch update requires one delta per input");
        learningRate(learningRate);
        int count = inputs.length;
        for (int s = 0; s < count; s++) {
            shape(inputs[s], prevLayerNumberOfNeurons, "Batch layer input " + s);
            vector(inputs[s], "Batch layer input " + s);
            shape(deltas[s], neurons, "Batch layer delta " + s);
            vector(deltas[s], "Batch layer delta " + s);
        }
        try {
            for (int j = 0; j < prevLayerNumberOfNeurons; j++) {
                for (int i = 0; i < neurons; i++) {
                    double step;
                    if (count == 1) {
                        // Keep the original single-sample arithmetic order.
                        step = learningRate * deltas[0][i] * inputs[0][j];
                    } else {
                        double gradient = 0;
                        for (int s = 0; s < count; s++) {
                            gradient += inputs[s][j] * deltas[s][i];
                        }
                        step = learningRate * (gradient / count);
                    }
                    double updated = weights[j][i] - step;
                    if (!Double.isFinite(updated)) finite(updated, "Weight [" + j + "][" + i + "]");
                    weights[j][i] = updated;
                }
            }
            for (int i = 0; i < neurons; i++) {
                double gradient = 0;
                for (int s = 0; s < count; s++) gradient += deltas[s][i];
                double updated = bias[i] - learningRate * (gradient / count);
                if (!Double.isFinite(updated)) finite(updated, "Bias [" + i + "]");
                bias[i] = updated;
            }
        } catch (RuntimeException e) {
            throw context(Code.LAYER, "Batch parameter update failed; parameters may be partially updated: "
                    + weightsFileLocation, e);
        }
    }

    // Forward pass: takes input, returns output activations
    public abstract double[] forward(double[] input);


    // Update weights and biases using computed delta and stored input
    public abstract void updateWeights(double learningRate);
    public abstract void updateBiases(double learningRate);

    // Getters to access layer data
    public double[] getOutput() {
        return output;
    }
    protected double[] getOutputBeforeActivation()
    {
        return outputBeforeActivation;
    }
    public double[] getDelta(){
        return delta;
    }
    public double[][] getWeights(){
        return weights;
    }
    public double [] getBias()
    {
        return bias;
    }
    public int getSize() {
        return neurons;
    }

    public double[] getBiases() {
        return bias;
    }
}
