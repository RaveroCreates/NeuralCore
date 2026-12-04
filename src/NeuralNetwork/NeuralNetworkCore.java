package NeuralNetwork;

import static NeuralNetwork.exceptions.NeuralCoreException.*;

import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.LearningRate.LearningRateInterface;
import NeuralNetwork.ActivationFunctions.hidden.HiddenActivationFunction;
import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
import NeuralNetwork.config.HiddenLayerConfig;
import NeuralNetwork.config.OutputLayerConfig;
import NeuralNetwork.layers.hidden.HiddenLayer;
import NeuralNetwork.layers.hidden.HiddenLayerCalculation;
import NeuralNetwork.layers.InputLayer;
import NeuralNetwork.layers.output.OutputLayer;
import NeuralNetwork.layers.output.OutputLayerCalculation;
import NeuralNetwork.lossfunction.LossFunction;

import java.io.Serializable;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;

public class NeuralNetworkCore implements Serializable {
    private static final long serialVersionUID = -1172907009616769331L;

     public InputLayer inputLayer;
     public ArrayList<HiddenLayer> hiddenLayers = new ArrayList<>();
    public OutputLayer outputLayer;
     public LossFunction lossFunction;
     public String[] labels;
     private transient boolean forwardReady;

    /** Compatibility constructor: use one shared activation and initializer for all hidden layers. */
    public NeuralNetworkCore(int inputSize, int[] hiddenNeuronsSize, HiddenActivationFunction hiddenActivationFunction,
                             CompositeInitializer hiddenInitializer, int outputSize, OutputActivationFunction outputActivationFunction, CompositeInitializer outputInitializer, LossFunction lossFunction) throws InterruptedException {
        this(inputSize, sharedHiddenConfigs(hiddenNeuronsSize, hiddenActivationFunction, hiddenInitializer),
                new OutputLayerConfig(outputSize, outputActivationFunction, outputInitializer), lossFunction);
    }

    /**
     * Construct an independently configured dense network. All layer configurations are validated
     * before any initializer is invoked. An empty (or null) hidden configuration array is allowed.
     */
    public NeuralNetworkCore(int inputSize, HiddenLayerConfig[] hiddenConfigs,
                             OutputLayerConfig outputConfig, LossFunction lossFunction) throws InterruptedException {
        try {
            require(inputSize > 0, Code.CONFIGURATION, "Input size must be positive, got " + inputSize);
            require(lossFunction != null, Code.CONFIGURATION, "Loss function is required");
            require(outputConfig != null, Code.CONFIGURATION, "Output layer configuration is required");
            require(outputConfig.neurons() > 0, Code.CONFIGURATION,
                    "Output layer size must be positive, got " + outputConfig.neurons());
            require(outputConfig.initializer() != null, Code.CONFIGURATION, "Output layer initializer is required");

            HiddenLayerConfig[] configs = hiddenConfigs == null ? new HiddenLayerConfig[0] : hiddenConfigs.clone();
            int[] sizes = new int[configs.length];
            for (int i = 0; i < configs.length; i++) {
                HiddenLayerConfig config = configs[i];
                String name = "Hidden layer " + (i + 1);
                require(config != null, Code.CONFIGURATION, name + " configuration is required");
                require(config.neurons() > 0, Code.CONFIGURATION, name + " size must be positive, got " + config.neurons());
                require(config.activation() != null, Code.CONFIGURATION, name + " activation is required");
                require(config.initializer() != null, Code.CONFIGURATION, name + " initializer is required");
                sizes[i] = config.neurons();
            }

            this.lossFunction = lossFunction;
            inputLayer = new InputLayer(inputSize);
            int previous = inputSize;
            for (int i = 0; i < configs.length; i++) {
                HiddenLayerConfig config = configs[i];
                int next = i + 1 < configs.length ? sizes[i + 1] : outputConfig.neurons();
                String description = "Hidden layer " + (i + 1) + " (" + previous + " -> " + config.neurons()
                        + ", next size " + next + ") construction failed";
                try {
                    hiddenLayers.add(new HiddenLayer(previous, config.neurons(), next, sizes,
                            config.initializer(), config.activation(), i + 1));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw context(Code.LAYER, description, context(Code.INTERRUPTED, "Initialization interrupted", e));
                } catch (RuntimeException e) {
                    throw context(Code.LAYER, description, e);
                }
                previous = config.neurons();
            }

            int outputSize = outputConfig.neurons();
            try {
                // Preserve the legacy terminal fanOut convention for custom initializers.
                outputLayer = new OutputLayer(previous, outputSize, outputSize,
                        outputConfig.initializer(), outputConfig.activation());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw context(Code.LAYER, "Output layer (" + previous + " -> " + outputSize + ") construction failed",
                        context(Code.INTERRUPTED, "Initialization interrupted", e));
            } catch (RuntimeException e) {
                throw context(Code.LAYER, "Output layer (" + previous + " -> " + outputSize + ") construction failed", e);
            }
        } catch (RuntimeException e) {
            throw context(Code.NETWORK, "Network construction failed", e);
        }
    }

    private static HiddenLayerConfig[] sharedHiddenConfigs(int[] sizes, HiddenActivationFunction activation,
                                                            CompositeInitializer initializer) {
        if (sizes == null) return new HiddenLayerConfig[0];
        HiddenLayerConfig[] configs = new HiddenLayerConfig[sizes.length];
        for (int i = 0; i < sizes.length; i++) {
            configs[i] = new HiddenLayerConfig(sizes[i], activation, initializer);
        }
        return configs;
    }

    // Simple forward pass through layers
    public double[] forward(double[] input) {
        forwardReady = false;
        try {
        inputLayer.setNeuronsValue(input);
        double[] currentOutput = inputLayer.getNeuronsValue();

        for (HiddenLayer hl : hiddenLayers) {
            currentOutput = hl.forward(currentOutput);
//            System.out.println("Output for "+hl.layerNumber+" "+Arrays.toString(currentOutput));
//            System.out.println();
        }

//       System.out.println("Output Layer Output"+Arrays.toString(outputLayer.forward(currentOutput)));
//        System.out.println();
        double[] result = outputLayer.forward(currentOutput);
        forwardReady = true;
        return result;

        } catch (RuntimeException e) {
            throw context(Code.NETWORK, "Forward propagation failed", e);
        }
    }

    /**
     * Returns the predicted class index. A single sigmoid output is treated
     * as a binary classifier with a threshold of 0.5; use forward() for regression.
     */
    public int predict(double[] input) {
        double[] output = forward(input);
        if (output.length == 0) {
            throw error(Code.STATE, "Cannot predict with an empty output layer");
        }
        if (output.length == 1) {
            return output[0] >= 0.5 ? 1 : 0;
        }

        int maxIndex = 0;
        for (int i = 1; i < output.length; i++) {
            if (output[i] > output[maxIndex]) {
                maxIndex = i;
            }
        }
        return maxIndex;
    }

    // Backward pass: backpropagation
    public void backward(double[] expected,double learningRate) {
        learningRate(learningRate);
        try {
        generateDelta(expected);

        outputLayer.updateLayer(learningRate);

        for(int i = hiddenLayers.size() - 1; i >= 0; i--) {
            HiddenLayer currentLayer = hiddenLayers.get(i);
            currentLayer.updateLayer(learningRate);
        }

        } catch (RuntimeException e) {
            forwardReady = false;
            throw context(Code.NETWORK, "Backpropagation or parameter update failed; parameters may be partially updated", e);
        }
    }

    public void generateDelta(double[] expected)
    {
        require(forwardReady, Code.STATE, "Run a successful forward pass before calculating gradients");
        shape(expected, outputLayer.getSize(), "Target");
        vector(expected, "Target");
        try {
        // Calculate delta
        outputLayer.calculateDelta(expected, lossFunction);

        // For hidden layers, backpropagation delta starting from last hidden layer
        double[] nextDelta = outputLayer.getDelta();
        double[][] nextWeights = outputLayer.getWeights();

        for (int i = hiddenLayers.size() - 1; i >= 0; i--) {
            HiddenLayer currentLayer = hiddenLayers.get(i);

            currentLayer.calculateDelta(nextWeights,nextDelta);

            // Prepare for next iteration
            nextDelta = currentLayer.getDelta();
            nextWeights = currentLayer.getWeights();
        }

        } catch (RuntimeException e) {
            throw context(Code.NETWORK, "Gradient calculation failed", e);
        }
    }

    public double[] train(double[][] inputs, double[][] targets, int epochs, LearningRateInterface learningRateInterface, double initialLearningRate) {
        return train(inputs, targets, epochs, learningRateInterface, initialLearningRate, null);
    }

    public double[] train(double[][] inputs, double[][] targets, int epochs, LearningRateInterface learningRateInterface, double initialLearningRate, EpochRecorder recorder) {
        require(inputs != null && targets != null && inputs.length > 0 && inputs.length == targets.length,
                Code.SHAPE, "Training requires nonempty inputs and one target per sample");
        require(epochs > 0 && learningRateInterface != null, Code.CONFIGURATION, "Training requires positive epochs and a learning-rate schedule");
        learningRate(initialLearningRate);
        double[] loss= new double[epochs];
        if (learningRateInterface instanceof NeuralNetwork.LearningRate.PolynomialDecay) {
             ((NeuralNetwork.LearningRate.PolynomialDecay) learningRateInterface).maxEpoch=epochs;
        }

        if (recorder != null) recorder.record(this, 0, null);
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            double lr;
            try {
                lr = learningRateInterface.getLearningRate(epoch,initialLearningRate);
                learningRate(lr);
            } catch (RuntimeException e) {
                throw context(Code.TRAINING, "Epoch " + (epoch + 1) + ": learning rate schedule " + learningRateInterface.getClass().getSimpleName(), e);
            }

            // Loop over all training examples
            for (int i = 0; i < inputs.length; i++) {
                try {
                if (Thread.currentThread().isInterrupted()) throw error(Code.INTERRUPTED, "Training interrupted");
                double[] input = inputs[i];
                double[] target = targets[i];

                // 1️⃣ Forward propagation
                double[] output = forward(input);

                // 2️⃣ Compute loss for this sample
                double sampleLoss;
                try {
                    shape(target, output.length, "Target");
                    vector(target, "Target");
                    sampleLoss = lossFunction.loss(target, output);
                    finite(sampleLoss, "Loss");
                    finite(totalLoss + sampleLoss, "Accumulated loss");
                } catch (RuntimeException e) {
                    throw context(Code.LOSS, lossFunction.getClass().getSimpleName() + " loss calculation failed", e);
                }
                totalLoss += sampleLoss;

                // 3️⃣ Backpropagation
                backward(target,lr);
                } catch (RuntimeException e) {
                    forwardReady = false;
                    throw context(Code.TRAINING, "Epoch " + (epoch + 1) + "/" + epochs + ", sample " + (i + 1) + "/" + inputs.length + " failed", e);
                }
            }
            loss[epoch]=totalLoss / inputs.length;
            if (recorder != null) recorder.record(this, epoch + 1, loss[epoch]);

            System.out.println("Epoch " + (epoch + 1) + ", Loss: " + (totalLoss / inputs.length));
        }
        return loss;
    }

    /**
     * Mini-batch training. Workers read the same model parameters and use
     * independent calculation objects for each batch slot. Parameters are
     * updated only after all computations finish successfully.
     *
     * With one worker, computation runs on the calling thread. With more
     * workers, threads are reused across batches and epochs; shared activation
     * and loss implementations must be thread-safe.
     * Do not modify parameters, layer configuration, inputs or targets during
     * training, or call other network operations concurrently.
     * The legacy forward state is not populated; run forward() before using
     * the original stateful backward() or layer activation getters.
     */
    public double[] train(double[][] inputs, double[][] targets, int epochs,
                          LearningRateInterface learningRateInterface, double initialLearningRate,
                          int batchSize, int workers) {
        return train(inputs, targets, epochs, learningRateInterface, initialLearningRate, batchSize, workers, null);
    }

    public double[] train(double[][] inputs, double[][] targets, int epochs,
                          LearningRateInterface learningRateInterface, double initialLearningRate,
                          int batchSize, int workers, EpochRecorder recorder) {
        require(inputs != null && targets != null && inputs.length > 0
                && inputs.length == targets.length, Code.SHAPE,
                "Training requires nonempty inputs and one target per sample");
        require(epochs > 0 && learningRateInterface != null, Code.CONFIGURATION,
                "Training requires positive epochs and a learning-rate schedule");
        require(batchSize > 0 && workers > 0, Code.CONFIGURATION,
                "Batch size and worker count must be positive");
        learningRate(initialLearningRate);
        forwardReady = false;
        int capacity = Math.min(batchSize, inputs.length);
        int hiddenCount = hiddenLayers.size();
        HiddenLayerCalculation[][] hiddenCalc = new HiddenLayerCalculation[capacity][hiddenCount];
        OutputLayerCalculation[] outputCalc = new OutputLayerCalculation[capacity];
        for (int s = 0; s < capacity; s++) {
            for (int l = 0; l < hiddenCount; l++) {
                hiddenCalc[s][l] = new HiddenLayerCalculation(hiddenLayers.get(l));
            }
            outputCalc[s] = new OutputLayerCalculation(outputLayer);
        }
        double[] sampleLosses = new double[capacity];
        double[] loss = new double[epochs];
        if (learningRateInterface instanceof NeuralNetwork.LearningRate.PolynomialDecay) {
            ((NeuralNetwork.LearningRate.PolynomialDecay) learningRateInterface).maxEpoch = epochs;
        }
        if (recorder != null) recorder.record(this, 0, null);
        try (BatchWorkers batchWorkers = new BatchWorkers(inputs, targets, hiddenCalc, outputCalc,
                sampleLosses, Math.min(workers, capacity))) {
            for (int epoch = 0; epoch < epochs; epoch++) {
                double totalLoss = 0;
                double lr;
                try {
                    lr = learningRateInterface.getLearningRate(epoch, initialLearningRate);
                    learningRate(lr);
                } catch (RuntimeException e) {
                    throw context(Code.TRAINING, "Epoch " + (epoch + 1) + ": learning rate schedule "
                            + learningRateInterface.getClass().getSimpleName(), e);
                }
                for (int offset = 0; offset < inputs.length; ) {
                    int count = Math.min(capacity, inputs.length - offset);
                    String batch = "Epoch " + (epoch + 1) + "/" + epochs
                            + ", batch samples " + (offset + 1) + "-" + (offset + count);
                    try {
                        batchWorkers.runBatch(offset, count);
                        // Check loss and cancellation before writing any parameters.
                        for (int s = 0; s < count; s++) {
                            totalLoss += sampleLosses[s];
                            finite(totalLoss, "Accumulated loss");
                        }
                        if (Thread.currentThread().isInterrupted()) throw error(Code.INTERRUPTED, "Training interrupted");
                        // Reuse small reference arrays for each layer; no gradient matrix.
                        double[][] layerInputs = new double[count][];
                        double[][] layerDeltas = new double[count][];
                        try {
                            for (int s = 0; s < count; s++) {
                                layerInputs[s] = outputCalc[s].getInput();
                                layerDeltas[s] = outputCalc[s].getDelta();
                            }
                            outputLayer.updateLayer(layerInputs, layerDeltas, lr);
                            for (int l = hiddenCount - 1; l >= 0; l--) {
                                for (int s = 0; s < count; s++) {
                                    layerInputs[s] = hiddenCalc[s][l].getInput();
                                    layerDeltas[s] = hiddenCalc[s][l].getDelta();
                                }
                                hiddenLayers.get(l).updateLayer(layerInputs, layerDeltas, lr);
                            }
                        } catch (RuntimeException e) {
                            throw context(Code.NETWORK, "Batch parameter update failed; parameters may be partially updated", e);
                        }
                        inputLayer.setNeuronsValue(inputs[offset + count - 1]);
                    } catch (RuntimeException e) {
                        throw context(Code.TRAINING, batch + " failed", e);
                    }
                    offset += count;
                }
                loss[epoch] = totalLoss / inputs.length;
                if (recorder != null) recorder.record(this, epoch + 1, loss[epoch]);
                System.out.println("Epoch " + (epoch + 1) + ", Loss: " + loss[epoch]);
            }
        }
        return loss;
    }

    // Compute a single sample without writing any model parameters or legacy layer state.
    private double computeSample(double[] input, double[] expected,
                                 HiddenLayerCalculation[] hiddenCalc, OutputLayerCalculation outputCalc) {
        if (Thread.currentThread().isInterrupted()) throw error(Code.INTERRUPTED, "Training interrupted");
        shape(input, inputLayer.getNeurons(), "Input layer");
        vector(input, "Input layer");
        double[] current = input;
        for (HiddenLayerCalculation calculation : hiddenCalc) {
            current = calculation.forward(current);
        }
        double[] output = outputCalc.forward(current);
        double sampleLoss;
        try {
            shape(expected, output.length, "Target");
            vector(expected, "Target");
            sampleLoss = lossFunction.loss(expected, output);
            finite(sampleLoss, "Loss");
        } catch (RuntimeException e) {
            throw context(Code.LOSS, lossFunction.getClass().getSimpleName() + " loss calculation failed", e);
        }
        outputCalc.calculateDelta(expected, lossFunction);
        double[] nextDelta = outputCalc.getDelta();
        double[][] nextWeights = outputLayer.getWeights();
        for (int l = hiddenCalc.length - 1; l >= 0; l--) {
            hiddenCalc[l].calculateDelta(nextWeights, nextDelta);
            nextDelta = hiddenCalc[l].getDelta();
            nextWeights = hiddenLayers.get(l).getWeights();
        }
        return sampleLoss;
    }

    private void computeRange(double[][] inputs, double[][] targets, int offset,
                              int start, int end, HiddenLayerCalculation[][] hiddenCalc,
                              OutputLayerCalculation[] outputCalc, double[] sampleLosses) {
        for (int s = start; s < end; s++) {
            int sample = offset + s;
            try {
                sampleLosses[s] = computeSample(inputs[sample], targets[sample], hiddenCalc[s], outputCalc[s]);
            } catch (RuntimeException e) {
                throw context(Code.TRAINING, "Sample " + (sample + 1) + "/" + inputs.length + " failed", e);
            }
        }
    }

    /**
     * Training-local workers. Each generation represents one batch. The
     * monitor publishes the next batch (and its updated weights), and also
     * publishes completed computations back to the training thread.
     */
    private final class BatchWorkers implements AutoCloseable {
        private final double[][] inputs, targets;
        private final HiddenLayerCalculation[][] hiddenCalc;
        private final OutputLayerCalculation[] outputCalc;
        private final double[] sampleLosses;
        private final Thread[] threads;
        private final Throwable[] failures;

        // All mutable coordination state is guarded by this object's monitor.
        private int started, offset, count, remaining;
        private long generation;
        private boolean stopping;

        BatchWorkers(double[][] inputs, double[][] targets,
                     HiddenLayerCalculation[][] hiddenCalc, OutputLayerCalculation[] outputCalc,
                     double[] sampleLosses, int workers) {
            this.inputs = inputs;
            this.targets = targets;
            this.hiddenCalc = hiddenCalc;
            this.outputCalc = outputCalc;
            this.sampleLosses = sampleLosses;
            // With a single worker, use the calling thread, as before.
            threads = new Thread[workers == 1 ? 0 : workers];
            failures = new Throwable[threads.length];
            try {
                for (int t = 0; t < threads.length; t++) {
                    final int worker = t;
                    threads[t] = new Thread(() -> work(worker), "NeuralCore-worker-" + t);
                    threads[t].start();
                    started++;
                }
            } catch (RuntimeException | Error e) {
                try {
                    close();
                } catch (RuntimeException cleanup) {
                    e.addSuppressed(cleanup);
                }
                throw context(Code.TRAINING, "Could not start batch workers", e);
            }
        }

        private void work(int worker) {
            long seen = 0;
            try {
                while (true) {
                    int batchOffset, batchCount;
                    synchronized (this) {
                        // Completion notifications and spurious wakeups must not
                        // let a worker start before the next batch is published.
                        while (!stopping && seen == generation) wait();
                        if (stopping) return;
                        seen = generation;
                        batchOffset = offset;
                        batchCount = count;
                    }

                    // No monitor is held while calculating: workers run in parallel.
                    int start = (int) ((long) worker * batchCount / threads.length);
                    int end = (int) ((long) (worker + 1) * batchCount / threads.length);
                    Throwable failure = null;
                    try {
                        computeRange(inputs, targets, batchOffset, start, end,
                                hiddenCalc, outputCalc, sampleLosses);
                        if (Thread.currentThread().isInterrupted())
                            throw error(Code.INTERRUPTED, "Batch worker interrupted");
                    } catch (Throwable e) {
                        failure = e;
                    }
                    synchronized (this) {
                        failures[worker] = failure;
                        if (--remaining == 0) notifyAll();
                    }
                    if (failure != null) return;
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                synchronized (this) {
                    if (!stopping) {
                        failures[worker] = context(Code.INTERRUPTED, "Batch worker interrupted while waiting", e);
                        stopping = true;
                        notifyAll();
                    }
                }
            }
        }

        synchronized void runBatch(int offset, int count) {
            if (Thread.currentThread().isInterrupted()) throw error(Code.INTERRUPTED, "Training interrupted");
            if (threads.length == 0) {
                computeRange(inputs, targets, offset, 0, count, hiddenCalc, outputCalc, sampleLosses);
                return;
            }
            checkFailures();
            require(!stopping, Code.STATE, "Batch workers have stopped");
            this.offset = offset;
            this.count = count;
            remaining = threads.length;
            generation++;
            // The previous batch's gradient descent has already finished.
            notifyAll();
            try {
                while (remaining != 0 && !stopping) wait();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                // try-with-resources will interrupt and join all workers.
                throw context(Code.INTERRUPTED, "Training interrupted while waiting for workers", e);
            }
            checkFailures();
            require(!stopping, Code.STATE, "Batch workers stopped before completion");
            if (Thread.currentThread().isInterrupted()) throw error(Code.INTERRUPTED, "Training interrupted");
        }

        private void checkFailures() {
            for (int t = 0; t < failures.length; t++) {
                if (failures[t] != null) throw context(Code.TRAINING, "Worker " + (t + 1) + " failed", failures[t]);
            }
        }

        @Override
        public void close() {
            boolean cancel;
            synchronized (this) {
                cancel = remaining != 0 || stopping;
                stopping = true;
                notifyAll();
            }
            // Interrupt active calculations on failure/cancellation. On normal
            // completion the waiting workers simply wake up and exit.
            if (cancel) for (int t = 0; t < started; t++) threads[t].interrupt();
            boolean interrupted = Thread.interrupted();
            for (int t = 0; t < started; t++) {
                while (true) {
                    try {
                        threads[t].join();
                        break;
                    } catch (InterruptedException e) {
                        interrupted = true;
                        for (int j = 0; j < started; j++) threads[j].interrupt();
                    }
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt();
                throw error(Code.INTERRUPTED, "Training interrupted while stopping workers");
            }
        }
    }

    /** Explicit debug snapshot, using the original data/ directory layout. */
    public void exportCsvSnapshot() {
        exportCsvSnapshot(Path.of("data"));
    }

    /**
     * Export the current weights, biases and last accepted input (if available).
     * No CSV files are created by construction, forward propagation or training.
     * Use a separate directory per model or snapshot to avoid overwriting exports.
     * Call this outside training; like training, the network is not thread-safe.
     */
    public void exportCsvSnapshot(Path directory) {
        require(directory != null, Code.CONFIGURATION, "CSV snapshot directory is required");
        try {
            for (int i = 0; i < hiddenLayers.size(); i++) {
                String name = "hiddenLayer" + (i + 1) + ".csv";
                hiddenLayers.get(i).exportCsv(directory.resolve("Weights").resolve(name),
                        directory.resolve("Bias").resolve(name));
            }
            outputLayer.exportCsv(directory.resolve("Weights/outputLayer.csv"),
                    directory.resolve("Bias/outputLayer.csv"));
            if (inputLayer.getNeuronsValue() != null) {
                inputLayer.exportCsv(directory.resolve("Input/inputLayer.csv"));
            }
        } catch (RuntimeException e) {
            throw context(Code.PERSISTENCE, "CSV snapshot export failed: " + directory, e);
        }
    }

    public String hiddenLayerWeights() {
        StringBuilder sb = new StringBuilder();
        sb.append("[HiddenLayer Weights]\n");
        int layerIndex = 1;
        for (HiddenLayer hiddenLayer : hiddenLayers) {
            double[][] weights = hiddenLayer.getWeights();
            sb.append("[Layer ").append(layerIndex).append("]\n");

            for (double[] row : weights) {
                sb.append(Arrays.toString(row));
                sb.append("\n");
            }

            sb.append("[/Layer").append(layerIndex).append("]\n");
            layerIndex++;
        }
        sb.append("[/HiddenLayer Weights]");

        return sb.toString();
    }

    public String hiddenLayerBiases() {
        StringBuilder sb = new StringBuilder();
        int layerIndex = 1;
        sb.append("[HiddenLayer Biases]\n");
        for (HiddenLayer hiddenLayer : hiddenLayers) {
            double[] biases = hiddenLayer.getBiases();
            sb.append("[Layer ").append(layerIndex).append("]\n");
            sb.append(Arrays.toString(biases)).append("\n");
            sb.append("[/Layer ").append(layerIndex).append("]\n");
            layerIndex++;
        }
        sb.append("[/HiddenLayer Biases]");
        return sb.toString();
    }



    public String outputLayerWeights() {
        StringBuilder sb = new StringBuilder();
        double[][] weights = outputLayer.getWeights();

        sb.append("[OutputLayer Weights]\n");

        for (double[] row : weights) {
            sb.append(Arrays.toString(row));
            sb.append("\n");
        }
        sb.append("[/OutputLayer Weights]");
        return sb.toString();
    }


    public String outputLayerBiases() {
        StringBuilder sb= new StringBuilder();
        double[] biases = outputLayer.getBiases();
        sb.append("[OutputLayer Biases]\n");
        sb.append(Arrays.toString(biases)); // Remove last comma and space
        sb.append("\n[/OutputLayer Biases]");
        return sb.toString();
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder().append(inputLayer).append("\n");
        for (HiddenLayer layer : hiddenLayers) sb.append(layer).append("\n");
        return sb.append(outputLayer).append("\n[LossFunction]\nLossFunction: ")
                .append(lossFunction.getClass().getSimpleName()).append(",\n[/LossFunction]").toString();
    }

    public void setLabels(String[] labels) {
        this.labels = labels;
    }
}
