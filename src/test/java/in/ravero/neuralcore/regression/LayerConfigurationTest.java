package in.ravero.neuralcore.regression;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.config.HiddenLayerConfig;
import in.ravero.neuralcore.config.OutputLayerConfig;
import in.ravero.neuralcore.activation.hidden.*;
import in.ravero.neuralcore.activation.output.*;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.bias.ZeroInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.HeInitialization;
import in.ravero.neuralcore.initializer.weight.uniform.XavierInitialization;
import in.ravero.neuralcore.exceptions.NeuralCoreException;
import in.ravero.neuralcore.exceptions.NeuralCoreException.Code;
import in.ravero.neuralcore.layers.TrainableLayer;
import in.ravero.neuralcore.loss.*;
import in.ravero.neuralcore.persistence.SaveNeuralNetwork;
import java.nio.file.*;
import java.util.*;

/** Integration and numerical gradient checks for independent dense layer configurations. */
public class LayerConfigurationTest {
    static int passed, derivatives;
    static double maxError;
    @FunctionalInterface interface Task { void run() throws Exception; }
    static void check(String label, boolean valid) {
        if (!valid) throw new AssertionError(label);
        passed++;
        System.out.println("PASS: " + label);
    }
    static NeuralCoreException expect(String label, Code root, String message, Task task) throws Exception {
        try { task.run(); }
        catch (NeuralCoreException e) {
            check(label, e.getCode() == Code.NETWORK && e.getRootCode() == root && e.diagnostic().contains(message));
            return e;
        }
        throw new AssertionError(label + ": expected " + root);
    }
    static CompositeInitializer fixed(double w, double b) {
        return new CompositeInitializer((in, size, out) -> {
            double[][] values = new double[in][size];
            for (int i = 0; i < in; i++) for (int j = 0; j < size; j++)
                values[i][j] = w + i * .013 - j * .021;
            return values;
        }, size -> { double[] values = new double[size]; Arrays.fill(values, b); return values; });
    }
    static boolean dimensions(TrainableLayer layer, int in, int size) {
        return layer.getWeights().length == in && layer.getSize() == size
                && Arrays.stream(layer.getWeights()).allMatch(row -> row.length == size)
                && layer.getBiases().length == size;
    }
    static void gradients(String name, NeuralNetworkCore net, double[] x, double[] y) {
        // Existing regression harness independently finite-differences every parameter.
        double error = GradientRegressionTest.gradError(net, x, y);
        int count = 0;
        for (TrainableLayer layer : GradientRegressionTest.layers(net))
            count += layer.getWeights().length * layer.getSize() + layer.getSize();
        derivatives += count;
        maxError = Math.max(maxError, error);
        check(name + " (" + count + " parameters)", error < 1e-7);
    }
    public static void main(String[] args) throws Exception {
        double[] x = {.6, .4, -.1}, y = {.1, .2, .3, .4};
        var first = fixed(.2, .1); var second = fixed(-.15, .05); var third = fixed(.3, -.1);
        var relu = new Relu(); var sigmoid = new Sigmoid();
        var configs = new HiddenLayerConfig[]{new HiddenLayerConfig(5, relu, first), new HiddenLayerConfig(2, sigmoid, second)};
        var net = new NeuralNetworkCore(3, configs, new OutputLayerConfig(4, new SoftMax(), third), new CrossEntropy());
        check("Distinct layer activations", net.hiddenLayers.get(0).activationFunction == relu && net.hiddenLayers.get(1).activationFunction == sigmoid);
        check("Distinct initializer instances", net.hiddenLayers.get(0).initializer == first && net.hiddenLayers.get(1).initializer == second && net.outputLayer.initializer == third);
        check("Independent initialized parameters", net.hiddenLayers.get(0).weights[0][0] == .2 && net.hiddenLayers.get(1).weights[0][0] == -.15 && net.outputLayer.weights[0][0] == .3 && net.hiddenLayers.get(1).bias[0] == .05);
        check("Expanding and contracting dimensions", dimensions(net.hiddenLayers.get(0), 3, 5) && dimensions(net.hiddenLayers.get(1), 5, 2) && dimensions(net.outputLayer, 2, 4));
        check("Mixed activation metadata", net.toString().contains("Relu") && net.toString().contains("Sigmoid") && net.toString().contains("SoftMax"));
        check("Output has four probabilities", net.forward(x).length == 4 && Math.abs(Arrays.stream(net.forward(x)).sum() - 1) < 1e-12);
        gradients("ReLU -> Sigmoid -> Softmax/CE", net, x, y);
        var reverse = new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(2, new Sigmoid(), first), new HiddenLayerConfig(5, new LeakyRelu(), second)}, new OutputLayerConfig(4, new OSigmoid(), third), new MeanSquareMethod());
        gradients("Sigmoid -> LeakyReLU -> Sigmoid/MSE", reverse, x, y);
        var deeper = new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(4, new Null(), first), new HiddenLayerConfig(3, new Relu(), second), new HiddenLayerConfig(2, new Sigmoid(), first)}, new OutputLayerConfig(4, null, third), new MeanSquareMethod());
        gradients("Identity -> ReLU -> Sigmoid -> identity/MSE", deeper, x, y);
        var direct = new NeuralNetworkCore(3, new HiddenLayerConfig[0], new OutputLayerConfig(4, null, third), new MeanSquareMethod());
        check("Zero hidden layers can expand output", direct.hiddenLayers.isEmpty() && dimensions(direct.outputLayer, 3, 4) && direct.toString().contains("ONull"));
        gradients("Direct expanding identity output", direct, x, y);
        check("Null hidden configuration means zero hidden layers", new NeuralNetworkCore(3, (HiddenLayerConfig[]) null, new OutputLayerConfig(4, null, third), new MeanSquareMethod()).hiddenLayers.isEmpty());
        double before = net.lossFunction.loss(y, net.forward(x));
        net.backward(y, .1);
        check("Mixed network backward reduces loss", net.lossFunction.loss(y, net.forward(x)) < before);
        var oldStyle = new NeuralNetworkCore(3, new int[]{5,2}, relu, first, 4, new OSigmoid(), third, new MeanSquareMethod());
        var newStyle = new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5, relu, first), new HiddenLayerConfig(2, relu, first)}, new OutputLayerConfig(4, new OSigmoid(), third), new MeanSquareMethod());
        check("Legacy constructor and new shared configuration agree", Arrays.equals(oldStyle.forward(x), newStyle.forward(x)));
        oldStyle.backward(y, .1); newStyle.backward(y, .1);
        check("Legacy and new updates agree", Arrays.equals(oldStyle.forward(x), newStyle.forward(x)));
        var calls = new ArrayList<String>();
        var tracking = new CompositeInitializer((in,size,out) -> {calls.add(in+":"+size+":"+out); return new double[in][size];}, double[]::new);
        new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5, relu, tracking), new HiddenLayerConfig(2, sigmoid, tracking)}, new OutputLayerConfig(4, null, tracking), new MeanSquareMethod());
        check("Correct previous/current/next initializer arguments", calls.equals(List.of("3:5:2", "5:2:4", "2:4:4")));
        calls.clear();
        expect("Validate late hidden config before initialization", Code.CONFIGURATION, "Hidden layer 2 size", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5, relu, tracking), new HiddenLayerConfig(0, sigmoid, tracking)}, new OutputLayerConfig(4, null, tracking), new MeanSquareMethod()));
        check("No weight initialization on invalid late config", calls.isEmpty());
        expect("Missing layer config", Code.CONFIGURATION, "Hidden layer 2 configuration", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5, relu, tracking), null}, new OutputLayerConfig(4, null, tracking), new MeanSquareMethod()));
        expect("Missing hidden activation", Code.CONFIGURATION, "Hidden layer 1 activation", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5, null, tracking)}, new OutputLayerConfig(4, null, tracking), new MeanSquareMethod()));
        expect("Missing hidden initializer", Code.CONFIGURATION, "Hidden layer 1 initializer", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5, relu, null)}, new OutputLayerConfig(4, null, tracking), new MeanSquareMethod()));
        expect("Missing output config", Code.CONFIGURATION, "Output layer configuration", () -> new NeuralNetworkCore(3, configs, null, new MeanSquareMethod()));
        expect("Missing output initializer", Code.CONFIGURATION, "Output layer initializer", () -> new NeuralNetworkCore(3, configs, new OutputLayerConfig(4, null, null), new MeanSquareMethod()));
        expect("Invalid output width", Code.CONFIGURATION, "Output layer size", () -> new NeuralNetworkCore(3, configs, new OutputLayerConfig(0, null, tracking), new MeanSquareMethod()));
        expect("Invalid input width", Code.CONFIGURATION, "Input size", () -> new NeuralNetworkCore(0, configs, new OutputLayerConfig(4, null, tracking), new MeanSquareMethod()));
        expect("Missing loss", Code.CONFIGURATION, "Loss function", () -> new NeuralNetworkCore(3, configs, new OutputLayerConfig(4, null, tracking), null));
        check("All invalid configs prevent initialization", calls.isEmpty());
        var bad = new CompositeInitializer((in,size,out) -> new double[in][size+1], double[]::new);
        var shapeError = expect("Hidden initializer shape and exact layer context", Code.SHAPE, "Hidden layer 2 (5 -> 2", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{configs[0],new HiddenLayerConfig(2,sigmoid,bad)}, new OutputLayerConfig(4,null,third),new MeanSquareMethod()));
        check("Initializer chain includes underlying shape", shapeError.diagnostic().contains("[LAYER]") && shapeError.diagnostic().contains("[INITIALIZATION]") && shapeError.diagnostic().contains("expected 2 values, got 3"));
        var wrongBias = new CompositeInitializer((in,size,out) -> new double[in][size], size -> new double[size+1]);
        expect("Output initializer bias shape", Code.SHAPE, "Output layer (2 -> 4)", () -> new NeuralNetworkCore(3, configs, new OutputLayerConfig(4,null,wrongBias),new MeanSquareMethod()));
        var badNumeric = new CompositeInitializer((in,size,out) -> {double[][] w = new double[in][size]; w[0][0] = Double.NaN; return w;}, double[]::new);
        expect("Layer nonfinite initializer", Code.NUMERICAL, "Hidden layer 2", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{configs[0],new HiddenLayerConfig(2,sigmoid,badNumeric)}, new OutputLayerConfig(4,null,third),new MeanSquareMethod()));
        var original = new IllegalArgumentException("custom initializer root");
        var throwing = new CompositeInitializer((in,size,out) -> {throw original;}, double[]::new);
        var failure = expect("Custom initializer failure", Code.INITIALIZATION, "Hidden layer 2", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[]{configs[0],new HiddenLayerConfig(2,sigmoid,throwing)}, new OutputLayerConfig(4,null,third),new MeanSquareMethod()));
        Throwable cause = failure; while(cause.getCause()!=null) cause=cause.getCause();
        check("Exact original exception preserved", cause==original);
        var interrupting = new CompositeInitializer((in,size,out) -> {throw new InterruptedException("custom cancellation");}, double[]::new);
        try {
            expect("Layer initializer interruption context", Code.INTERRUPTED, "Output layer (3 -> 4)", () -> new NeuralNetworkCore(3, new HiddenLayerConfig[0], new OutputLayerConfig(4,null,interrupting),new MeanSquareMethod()));
            check("Initializer interrupt flag retained", Thread.currentThread().isInterrupted());
        } finally {Thread.interrupted();}
        var real = new NeuralNetworkCore(3, new HiddenLayerConfig[]{new HiddenLayerConfig(5,new LeakyRelu(),new CompositeInitializer(new HeInitialization(),new ZeroInitializer())), new HiddenLayerConfig(2,new Sigmoid(),new CompositeInitializer(new XavierInitialization(),new ZeroInitializer()))}, new OutputLayerConfig(4,new SoftMax(),new CompositeInitializer(new XavierInitialization(),new ZeroInitializer())),new CrossEntropy());
        check("Built-in mixed initializer network runs", real.forward(x).length==4);
        Path model = Files.createTempFile("neuralcore-mixed-", ".dat");
        try {
            check("Mixed network save", SaveNeuralNetwork.save(net,model.toString()));
            var restored = SaveNeuralNetwork.load(model.toString());
            check("Mixed network reload preserves predictions and activations", Arrays.equals(net.forward(x),restored.forward(x)) && restored.hiddenLayers.get(0).activationFunction instanceof Relu && restored.hiddenLayers.get(1).activationFunction instanceof Sigmoid);
        } finally {Files.deleteIfExists(model);}
        System.out.println("ALL " + passed + " CHECKS PASSED; " + derivatives + " additional gradient comparisons; maximum absolute error " + maxError);
    }
}
