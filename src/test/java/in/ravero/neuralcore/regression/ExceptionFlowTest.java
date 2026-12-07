package in.ravero.neuralcore.regression;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.exceptions.NeuralCoreException;
import in.ravero.neuralcore.exceptions.NeuralCoreException.Code;
import in.ravero.neuralcore.activation.hidden.*;
import in.ravero.neuralcore.activation.output.*;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.Uniform;
import in.ravero.neuralcore.initializer.weight.WeightInitializer;
import in.ravero.neuralcore.learningrate.*;
import in.ravero.neuralcore.loss.*;
import in.ravero.neuralcore.image.DatasetToBinary;
import in.ravero.neuralcore.image.ImageResize;
import in.ravero.neuralcore.persistence.SaveNeuralNetwork;

import java.io.*;
import java.nio.file.*;
import java.util.Arrays;

/** Standalone integration tests: no dependency on JUnit or Maven. */
public class ExceptionFlowTest {
    private static int passed;
    @FunctionalInterface interface Task { void run() throws Exception; }

    private static void check(String name, boolean condition) {
        if (!condition) throw new AssertionError(name);
        passed++;
        System.out.println("PASS: " + name);
    }
    private static NeuralCoreException expect(String name, Code root, String message, Task task) throws Exception {
        try { task.run(); }
        catch (NeuralCoreException e) {
            check(name, e.getRootCode() == root && e.diagnostic().contains(message));
            return e;
        }
        throw new AssertionError(name + ": expected " + root);
    }
    private static CompositeInitializer initializer() {
        return new CompositeInitializer((in, size, out) -> {
            double[][] w = new double[in][size];
            for (int i = 0; i < in; i++) Arrays.fill(w[i], 0.2);
            return w;
        }, double[]::new);
    }
    private static NeuralNetworkCore model(int[] hidden, HiddenActivationFunction activation,
                                           OutputActivationFunction output, LossFunction loss) throws Exception {
        return new NeuralNetworkCore(2, hidden, activation, initializer(), 1, output, initializer(), loss);
    }
    public static void main(String[] args) throws Exception {
        NeuralNetworkCore n = model(new int[]{3, 2}, new Sigmoid(), new OSigmoid(), new MeanSquareMethod());
        double[] x = {0.4, 0.7}, y = {0.9};
        expect("Backward before forward", Code.STATE, "successful forward pass", () -> n.backward(y, 0.1));
        expect("Input shape", Code.SHAPE, "expected 2 values, got 1", () -> n.forward(new double[]{1}));
        expect("Nonfinite input", Code.NUMERICAL, "NaN", () -> n.forward(new double[]{Double.NaN, 1}));
        n.forward(x);
        expect("Target shape", Code.SHAPE, "expected 1 values, got 2", () -> n.generateDelta(new double[]{1, 0}));
        expect("Failed forward invalidates state", Code.SHAPE, "expected 2 values", () -> n.forward(new double[]{1}));
        expect("Cannot reuse stale forward state", Code.STATE, "successful forward pass", () -> n.generateDelta(y));
        double before = n.lossFunction.loss(y, n.forward(x));
        n.backward(y, .1);
        double after = n.lossFunction.loss(y, n.forward(x));
        check("Valid backward decreases loss", after < before);
        check("All hidden layers displayed", n.toString().contains("CurrentLayerNumber: 2"));
        NeuralNetworkCore noHidden = model(new int[]{}, null, null, new MeanSquareMethod());
        check("Zero hidden layers and identity output display", noHidden.toString().contains("ONull"));
        noHidden.forward(x);
        noHidden.backward(y, .1);
        check("Identity output backpropagation", Double.isFinite(noHidden.forward(x)[0]));
        NeuralCoreException training = expect("Training sample context", Code.SHAPE, "Epoch 1/2, sample 2/2", () ->
                n.train(new double[][]{x, {1}}, new double[][]{y, y}, 2, new Constant(), .1));
        check("Training retains network and root context", training.getCode() == Code.TRAINING && training.getCause() != null && training.diagnostic().contains("Input layer"));
        expect("Dataset row mismatch", Code.SHAPE, "one target per sample", () -> n.train(new double[][]{x}, new double[][]{}, 1, new Constant(), .1));
        expect("Invalid learning-rate schedule", Code.LEARNING_RATE, "positive step size", () -> new StepDecay(0, .5));
        expect("Nonfinite schedule result", Code.LEARNING_RATE, "Epoch 1", () -> n.train(new double[][]{x}, new double[][]{y}, 1, (epoch, rate) -> Double.NaN, .1));
        expect("Invalid hidden size", Code.CONFIGURATION, "Hidden layer 1", () -> model(new int[]{0}, new Sigmoid(), new OSigmoid(), new MeanSquareMethod()));
        CompositeInitializer bad = new CompositeInitializer((a,b,c) -> new double[1][1], double[]::new);
        expect("Malformed custom initializer", Code.SHAPE, "Weight initializer must return 2 rows", () -> new NeuralNetworkCore(2, new int[]{}, null, null, 1, null, bad, new MeanSquareMethod()));
        IllegalStateException original = new IllegalStateException("custom activation failed intentionally");
        HiddenActivationFunction broken = new HiddenActivationFunction() {
            public double activate(double value) { throw original; }
            public double derivative(double z, double a) { return 1; }
        };
        NeuralNetworkCore brokenModel = model(new int[]{2}, broken, new OSigmoid(), new MeanSquareMethod());
        NeuralCoreException activation = expect("Custom activation cause and neuron", Code.ACTIVATION, "neuron 0", () -> brokenModel.forward(x));
        Throwable cause = activation;
        while (cause.getCause() != null) cause = cause.getCause();
        check("Original exception preserved", cause == original);
        LossFunction badLoss = new LossFunction() {
            public double loss(double[] e, double[] a) { return 0; }
            public double[] derivative(double[] e, double[] a) { return new double[0]; }
        };
        NeuralNetworkCore lossModel = model(new int[]{}, null, new ONull(), badLoss);
        lossModel.forward(x);
        expect("Custom derivative shape", Code.SHAPE, "Loss derivative", () -> lossModel.generateDelta(y));
        expect("Direct loss shape", Code.SHAPE, "expected 1 values, got 2", () -> new MeanSquareMethod().loss(y, x));
        expect("Direct probability loss domain", Code.LOSS, "[0,1]", () -> new CrossEntropy().loss(y, new double[]{-1}));
        NeuralNetworkCore softmax = new NeuralNetworkCore(2, new int[]{}, null, null, 2, new SoftMax(), initializer(), new CrossEntropy());
        softmax.forward(x);
        expect("Softmax shortcut requires normalized target", Code.LOSS, "must sum to 1", () -> softmax.generateDelta(new double[]{0,0}));
        softmax.generateDelta(new double[]{1,0});
        check("Softmax valid gradient", Math.abs(Arrays.stream(softmax.outputLayer.getDelta()).sum()) < 1e-12);
        NeuralNetworkCore large = model(new int[]{}, null, new ONull(), new MeanSquareMethod());
        large.forward(new double[]{10,10});
        expect("Nonfinite parameter update", Code.NUMERICAL, "Weight [", () -> large.backward(new double[]{-100}, Double.MAX_VALUE));
        Thread.currentThread().interrupt();
        try {
            expect("Initializer interruption", Code.INTERRUPTED, "interrupted", () -> new Uniform(-1,1).initWeights(2,2,1));
            check("Interrupt flag restored", Thread.currentThread().isInterrupted());
        } finally { Thread.interrupted(); }
        Path temp = Files.createTempDirectory("neuralcore-exceptions-");
        Path missing = temp.resolve("missing.dat");
        NeuralCoreException missingModel = expect("Missing model file", Code.PERSISTENCE, missing.toString(), () -> SaveNeuralNetwork.load(missing.toString()));
        check("Model I/O cause preserved", missingModel.getCause() instanceof IOException);
        expect("Model save failure", Code.PERSISTENCE, temp.toString(), () -> SaveNeuralNetwork.save(n, temp.toString()));
        Path saved = temp.resolve("model.dat");
        check("Model save", SaveNeuralNetwork.save(n, saved.toString()));
        check("Model reload reproduces output", Arrays.equals(n.forward(x), SaveNeuralNetwork.load(saved.toString()).forward(x)));
        expect("Wrong serialized dataset type", Code.PERSISTENCE, "does not contain a dataset", () -> DatasetToBinary.load(saved.toString()));
        expect("Missing dataset directory", Code.DATASET, missing.toString(), () -> DatasetToBinary.createFromFolder(missing.toString(), 2, 2));
        expect("Missing image folder", Code.DATASET, missing.toString(), () -> ImageResize.createFromFolder(missing.toString(), temp.resolve("out").toString(), 2, 2));
        Path corrupt = temp.resolve("bad.png");
        Files.writeString(corrupt, "not an image");
        expect("Corrupt single image", Code.DATASET, corrupt.toString(), () -> DatasetToBinary.createFromSingleImage(corrupt.toString(), 2, 2));
        // Force a real I/O failure in an explicit snapshot; forward remains independent of disk.
        Path snapshot = temp.resolve("snapshot");
        Path csv = snapshot.resolve("Input/inputLayer.csv");
        Files.createDirectories(csv);
        try {
            n.forward(x);
            expect("CSV I/O error flows to network", Code.PERSISTENCE, "inputLayer.csv", () -> n.exportCsvSnapshot(snapshot));
        } finally { Files.delete(csv); }
        System.out.println("\nExample diagnostic:\n" + training.diagnostic());
        System.out.println("\nALL " + passed + " CHECKS PASSED");
    }
}
