package in.ravero.neuralcore.layers;

import in.ravero.neuralcore.initializer.CompositeInitializer;

import java.io.*;

public abstract class TrainableLayer implements Serializable {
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
        weights=initializer.initializeWeight(prevLayerNumberOfNeurons,neurons,nextLayerNumberOfNeurons);
        bias=initializer.initializeBias(neurons);
    }

    private double[] loadBiasFromCSV() {
        double[] bias = new double[neurons];
        try (BufferedReader reader = new BufferedReader(new FileReader(this.bFile))) {
            String line = reader.readLine();  // Read the first (and only) line
            if (line != null) {
                String[] parts = line.split(",");
                for (int i = 0; i < neurons && i < parts.length; i++) {
                    bias[i] = Double.parseDouble(parts[i]);
                }
            }
        } catch (IOException e) {
            System.err.println("Error loading biases: " + e.getMessage());
        } catch (NumberFormatException e) {
            System.err.println("Invalid number in bias file: " + e.getMessage());
        }
        return bias;
    }


    private double[][] loadWeightsFromCSV() {
        double[][] weights = new double[prevLayerNumberOfNeurons][neurons];
        try (BufferedReader reader = new BufferedReader(new FileReader(this.wFile))) {
            String line;
            int i = 0;
            while ((line = reader.readLine()) != null && i < prevLayerNumberOfNeurons) {
                String[] parts = line.split(",");
                for (int j = 0; j < neurons && j < parts.length; j++) {
                    weights[i][j] = Double.parseDouble(parts[j].trim());
                }
                i++;
            }
            if (i < prevLayerNumberOfNeurons) {
                System.err.println("Warning: fewer weight rows than expected.");
            }
        } catch (IOException e) {
            System.err.println("Error loading weights: " + e.getMessage());
        } catch (NumberFormatException e) {
            System.err.println("Invalid number in weight file: " + e.getMessage());
        }
        return weights;
    }


    protected void saveBiasToCSV() {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(this.bFile))) {
            for (int i = 0; i < neurons; i++) {
                writer.write(String.valueOf(bias[i]));
                if (i < neurons - 1) writer.write(",");
            }
        } catch (IOException e) {
            System.err.println("Error: " + e.getMessage());
        }
    }


    protected void saveWeightsToCSV() {
            try (BufferedWriter writer = new BufferedWriter(new FileWriter(this.wFile))) {
                for (int i = 0; i <prevLayerNumberOfNeurons; i++) {         // i → neuron in previous layer
                    for (int j = 0; j < neurons; j++) {  // j → neuron in current layer
                        writer.write(String.valueOf(weights[i][j]));
                        if (j < neurons - 1) writer.write(",");
                    }
                    writer.newLine();
                }
                System.out.println("Weights saved to " + wFile);
            } catch (IOException e) {
                System.err.println("Error: " + e.getMessage());
            }
    }


    public void updateLayer(double learningRate)
    {
        this.updateWeights(learningRate);
        this.updateBiases(learningRate);
//        this.saveBiasToCSV();
//        this.saveWeightsToCSV();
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
