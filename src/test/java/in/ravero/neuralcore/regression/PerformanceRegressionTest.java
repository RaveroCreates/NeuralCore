package in.ravero.neuralcore.regression;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.activation.hidden.Sigmoid;
import in.ravero.neuralcore.activation.output.OSigmoid;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.Uniform;
import in.ravero.neuralcore.initializer.weight.uniform.XavierInitialization;
import in.ravero.neuralcore.initializer.weight.normal.Normal;
import in.ravero.neuralcore.initializer.weight.normal.XavierNormalInitialization;
import in.ravero.neuralcore.initializer.bias.ZeroInitializer;
import in.ravero.neuralcore.learningrate.Constant;
import in.ravero.neuralcore.loss.MeanSquareMethod;
import in.ravero.neuralcore.exceptions.NeuralCoreException;
import in.ravero.neuralcore.exceptions.NeuralCoreException.Code;
import in.ravero.neuralcore.persistence.SaveNeuralNetwork;

import java.nio.file.*;
import java.util.Arrays;

/** Run from an empty working directory, with no existing data path. */
public class PerformanceRegressionTest {
    private static int passed;
    private static void check(String name, boolean ok) {
        if (!ok) throw new AssertionError(name);
        passed++;
        System.out.println("PASS: " + name);
    }
    private static CompositeInitializer initializer() {
        return new CompositeInitializer((in, size, out) -> {
            double[][] w = new double[in][size];
            for (double[] row : w) Arrays.fill(row, 0.2);
            return w;
        }, new ZeroInitializer());
    }
    private static NeuralNetworkCore model() throws Exception {
        return new NeuralNetworkCore(2, new int[]{2}, new Sigmoid(), initializer(),
                1, new OSigmoid(), initializer(), new MeanSquareMethod());
    }
    private static double[] parseRow(String row) {
        return Arrays.stream(row.split(",")).mapToDouble(Double::parseDouble).toArray();
    }
    private static double[][] readMatrix(Path path) throws Exception {
        return Files.readAllLines(path).stream().map(PerformanceRegressionTest::parseRow).toArray(double[][]::new);
    }
    private static boolean interrupted(Runnable task) {
        Thread.currentThread().interrupt();
        try { task.run(); return false; }
        catch (NeuralCoreException e) { return e.getRootCode() == Code.INTERRUPTED && Thread.currentThread().isInterrupted(); }
        finally { Thread.interrupted(); }
    }
    public static void main(String[] args) throws Exception {
        Path data = Path.of("data");
        if (Files.exists(data)) throw new IllegalStateException("Run in an empty working directory");
        Path temp = Files.createTempDirectory("neuralcore-performance-");
        NeuralNetworkCore n = model();
        check("Construction creates no data directory", !Files.exists(data));
        Path beforeInput = temp.resolve("before-input");
        n.exportCsvSnapshot(beforeInput);
        check("Before first input, snapshot exports only parameters", Files.isRegularFile(beforeInput.resolve("Weights/outputLayer.csv")) && !Files.exists(beforeInput.resolve("Input")));
        double[] x = {0.4, 0.7}, y = {0.9};
        double initialLoss = n.lossFunction.loss(y, n.forward(x));
        check("Forward creates no data directory", !Files.exists(data));
        n.train(new double[][]{x}, new double[][]{y}, 20, new Constant(), 0.1);
        check("Training creates no data directory", !Files.exists(data));
        check("Training still reduces loss", n.lossFunction.loss(y, n.forward(x)) < initialLoss);
        // A regular file named data makes the legacy automatic output paths unusable.
        Files.writeString(data, "not a directory");
        try {
            NeuralNetworkCore blocked = model();
            blocked.train(new double[][]{x}, new double[][]{y}, 2, new Constant(), 0.1);
            check("Construction and training work with blocked default CSV path", Files.readString(data).equals("not a directory"));
            try { blocked.exportCsvSnapshot(); throw new AssertionError("Expected CSV failure"); }
            catch (NeuralCoreException e) {
                check("Explicit snapshot retains persistence diagnostics", e.getRootCode() == Code.PERSISTENCE && e.diagnostic().contains("data"));
            }
        } finally { Files.delete(data); }
        Path snapshot = temp.resolve("trained");
        n.exportCsvSnapshot(snapshot);
        check("Hidden weights equal current trained weights", Arrays.deepEquals(readMatrix(snapshot.resolve("Weights/hiddenLayer1.csv")), n.hiddenLayers.getFirst().getWeights()));
        check("Output weights equal current trained weights", Arrays.deepEquals(readMatrix(snapshot.resolve("Weights/outputLayer.csv")), n.outputLayer.getWeights()));
        check("Biases equal current trained biases", Arrays.equals(readMatrix(snapshot.resolve("Bias/outputLayer.csv"))[0], n.outputLayer.getBiases()));
        check("Latest input exported", Arrays.equals(readMatrix(snapshot.resolve("Input/inputLayer.csv"))[0], x));
        check("Exported trained parameters differ from initial ones", !Arrays.deepEquals(readMatrix(beforeInput.resolve("Weights/outputLayer.csv")), readMatrix(snapshot.resolve("Weights/outputLayer.csv"))));
        String savedWeights = Files.readString(snapshot.resolve("Weights/outputLayer.csv"));
        n.forward(x); n.backward(y, 0.1);
        check("Training does not implicitly modify an exported snapshot", savedWeights.equals(Files.readString(snapshot.resolve("Weights/outputLayer.csv"))));
        n.exportCsvSnapshot(snapshot);
        check("Explicit re-export updates snapshot", !savedWeights.equals(Files.readString(snapshot.resolve("Weights/outputLayer.csv"))));
        n.exportCsvSnapshot();
        check("Default explicit export preserves legacy paths", Files.isRegularFile(data.resolve("Weights/outputLayer.csv")) && Files.isRegularFile(data.resolve("Input/inputLayer.csv")));
        Path modelFile = temp.resolve("model.dat");
        check("Binary model save and reload preserved", SaveNeuralNetwork.save(n, modelFile.toString()) && Arrays.equals(n.forward(x), SaveNeuralNetwork.load(modelFile.toString()).forward(x)));
        check("Uniform interruption is preserved", interrupted(() -> new Uniform(-1, 1).initWeights(2, 2, 1)));
        check("Normal interruption is preserved", interrupted(() -> { try { new Normal(0,1).initWeights(2,2,1); } catch (InterruptedException e) { throw new AssertionError(e); } }));
        double[][] uniform = new XavierInitialization().initWeights(64, 32, 1);
        double range = Math.sqrt(6.0 / (64 + 32));
        check("Xavier uniform range preserved", Arrays.stream(uniform).flatMapToDouble(Arrays::stream).allMatch(v -> Math.abs(v) <= range));
        double[][] normal = new XavierNormalInitialization().initWeights(128, 128, 1);
        double variance = Arrays.stream(normal).flatMapToDouble(Arrays::stream).map(v -> v*v).average().orElseThrow();
        check("Xavier normal variance preserved", Math.abs(variance / (2.0 / 256) - 1.0) < 0.1);
        System.out.println("ALL " + passed + " PERFORMANCE CHECKS PASSED");
    }
}
