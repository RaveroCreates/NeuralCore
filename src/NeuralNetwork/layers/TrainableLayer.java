package NeuralNetwork.layers;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.CompositeInitializer;

import java.io.*;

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

        weights = new double[prevLayerNumberOfNeurons][neurons];
        bias = new double[neurons];

        this.weightsFileLocation = weightsFileLocation;
        this.biasFileLocation = biasFileLocation;


        this.wFile = new File(weightsFileLocation);
        this.bFile = new File(biasFileLocation);

        AssignWeightsAndBias();

        saveWeightsToCSV();
        saveBiasToCSV();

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


    protected void saveBiasToCSV() {
        try {
            java.nio.file.Files.createDirectories(bFile.toPath().toAbsolutePath().getParent());
            try (BufferedWriter writer = new BufferedWriter(new FileWriter(this.bFile))) {
            for (int i = 0; i < neurons; i++) {
                writer.write(String.valueOf(bias[i]));
                if (i < neurons - 1) writer.write(",");
            }
        }
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot write CSV: " + bFile, e);
        }
    }


    protected void saveWeightsToCSV() {
            try {
            java.nio.file.Files.createDirectories(wFile.toPath().toAbsolutePath().getParent());
            try (BufferedWriter writer = new BufferedWriter(new FileWriter(this.wFile))) {
                for (int i = 0; i <prevLayerNumberOfNeurons; i++) {         // i → neuron in previous layer
                    for (int j = 0; j < neurons; j++) {  // j → neuron in current layer
                        writer.write(String.valueOf(weights[i][j]));
                        if (j < neurons - 1) writer.write(",");
                    }
                    writer.newLine();
                }
                System.out.println("Weights saved to " + wFile);
            }
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot write CSV: " + wFile, e);
            }
    }


    public void updateLayer(double learningRate)
    {
        require(input != null && delta != null, Code.STATE, "Calculate gradients before updating " + weightsFileLocation);
        learningRate(learningRate);
        try {
        this.updateWeights(learningRate);
        this.updateBiases(learningRate);
//        this.saveBiasToCSV();
//        this.saveWeightsToCSV();

        } catch (RuntimeException e) {
            throw context(Code.LAYER, "Parameter update failed: " + weightsFileLocation, e);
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
