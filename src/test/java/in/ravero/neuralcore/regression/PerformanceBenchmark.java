package in.ravero.neuralcore.regression;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.activation.hidden.LeakyRelu;
import in.ravero.neuralcore.activation.output.OSigmoid;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.bias.ZeroInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.XavierInitialization;
import in.ravero.neuralcore.initializer.weight.normal.XavierNormalInitialization;
import in.ravero.neuralcore.learningrate.Constant;
import in.ravero.neuralcore.loss.MeanSquareMethod;

import java.io.OutputStream;
import java.io.PrintStream;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** Simple repeatable wall-clock benchmark; run from a disposable working directory. */
public class PerformanceBenchmark {
    private static CompositeInitializer seeded(long seed) {
        Random random = new Random(seed);
        return new CompositeInitializer((in, size, out) -> {
            double[][] weights = new double[in][size];
            for (double[] row : weights)
                for (int i = 0; i < row.length; i++) row[i] = random.nextDouble() * 1.4 - 0.7;
            return weights;
        }, new ZeroInitializer());
    }

    private static double seconds(long start) {
        return (System.nanoTime() - start) / 1e9;
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        PrintStream report = System.out;
        try (PrintStream quiet = new PrintStream(OutputStream.nullOutputStream())) {
            System.setOut(quiet);
            try {
                if (args.length > 0 && args[0].equals("initializers")) {
                    long start = System.nanoTime();
                    new XavierInitialization().initWeights(128, 128, 1);
                    report.printf("Xavier uniform: %.6f s%n", seconds(start));
                    start = System.nanoTime();
                    new XavierNormalInitialization().initWeights(128, 128, 1);
                    report.printf("Xavier normal: %.6f s%n", seconds(start));
                    return;
                }
                double[][] inputs = new double[100][3], targets = new double[100][1];
                for (int i = 0; i < inputs.length; i++) {
                    inputs[i][0] = (i / 2) % 2;
                    inputs[i][1] = i % 2;
                    targets[i][0] = ((int) inputs[i][0]) ^ ((int) inputs[i][1]);
                }
                double[] elapsed = new double[3];
                for (int trial = 0; trial < elapsed.length; trial++) {
                    NeuralNetworkCore model = new NeuralNetworkCore(3, new int[]{6}, new LeakyRelu(), seeded(22),
                            1, new OSigmoid(), seeded(113), new MeanSquareMethod());
                    model.train(inputs, targets, 10, new Constant(), 0.15); // Warm up 1,000 samples.
                    long start = System.nanoTime();
                    double[] losses = model.train(inputs, targets, 100, new Constant(), 0.15);
                    elapsed[trial] = seconds(start);
                    report.printf("Run %d: %.6f s, final loss %.15f%n", trial + 1, elapsed[trial], losses[99]);
                }
                Arrays.sort(elapsed);
                report.printf("Median for 10,000 samples: %.6f s%n", elapsed[1]);
            } finally {
                System.setOut(report);
            }
        }
    }
}
