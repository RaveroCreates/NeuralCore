package Save;

import NeuralNetwork.EpochRecorder;
import NeuralNetwork.NeuralNetworkCore;
import NeuralNetwork.layers.TrainableLayer;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Streams checkpoints to disk without retaining copies of the model in memory. */
public final class RunWriter implements EpochRecorder, AutoCloseable {
    private final BufferedWriter out;
    private final Path output, temporary;
    private boolean started, failed;

    public RunWriter(Path destination, String name, NeuralNetworkCore model) throws IOException {
        output = destination.toAbsolutePath();
        String header = header(name, model);
        temporary = Files.createTempFile(output.getParent(), ".ncrun-", ".tmp");
        out = Files.newBufferedWriter(temporary, StandardCharsets.UTF_8);
        out.write(header);
    }
    private static String quote(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\');
            if (c < 32) b.append(String.format("\\u%04x", (int)c)); else b.append(c);
        }
        return b.append('"').toString();
    }
    private static String kind(Object o) {
        String full = o.getClass().getName();
        return switch (full) {
            case "NeuralNetwork.ActivationFunctions.hidden.Relu" -> "relu";
            case "NeuralNetwork.ActivationFunctions.hidden.LeakyRelu" -> "leaky_relu";
            case "NeuralNetwork.ActivationFunctions.hidden.Sigmoid", "NeuralNetwork.ActivationFunctions.output.OSigmoid" -> "sigmoid";
            case "NeuralNetwork.ActivationFunctions.hidden.Null", "NeuralNetwork.ActivationFunctions.output.ONull" -> "linear";
            case "NeuralNetwork.ActivationFunctions.output.SoftMax" -> "softmax";
            case "NeuralNetwork.lossfunction.MeanSquareMethod" -> "mse";
            case "NeuralNetwork.lossfunction.CrossEntropy" -> "cross_entropy";
            case "NeuralNetwork.lossfunction.BCrossEntropy" -> "binary_cross_entropy";
            default -> throw new IllegalArgumentException("Unsupported component: " + full);
        };
    }
    private static String layer(int n, Object a) {
        return "{\"size\":" + n + ",\"activation\":" + quote(kind(a)) + "}";
    }
    private static String header(String name, NeuralNetworkCore m) {
        StringJoiner layers = new StringJoiner(",", "[", "]");
        m.hiddenLayers.forEach(l -> layers.add(layer(l.getSize(), l.activationFunction)));
        layers.add(layer(m.outputLayer.getSize(), m.outputLayer.getActivation()));
        StringJoiner labels = new StringJoiner(",", "[", "]");
        if (m.labels != null) for (String label : m.labels) labels.add(quote(label));
        return "{\"version\":1,\"name\":" + quote(name) + ",\"inputSize\":" + m.inputLayer.getNeurons()
            + ",\"features\":[],\"examples\":[],\"labels\":" + labels + ",\"layers\":" + layers
            + ",\"loss\":" + quote(kind(m.lossFunction)) + ",\"frames\":[";
    }
    private void vector(double[] values) throws IOException {
        out.write('[');
        for (int i=0; i<values.length; i++) {
            if (!Double.isFinite(values[i])) throw new IOException("Non-finite parameter");
            if (i>0) out.write(',');
            out.write(Double.toString(values[i]));
        }
        out.write(']');
    }
    @Override public void record(NeuralNetworkCore model, int epoch, Double loss) {
        try {
            if (started) out.write(',');
            started = true;
            out.write("{\"epoch\":" + epoch + (loss == null ? "" : ",\"loss\":" + loss) + ",\"params\":[");
            List<TrainableLayer> layers = new ArrayList<>(model.hiddenLayers);
            layers.add(model.outputLayer);
            for (int l=0; l<layers.size(); l++) {
                TrainableLayer p = layers.get(l);
                if (l>0) out.write(',');
                out.write("{\"weights\":[");
                for (int i=0; i<p.weights.length; i++) { if (i>0) out.write(','); vector(p.weights[i]); }
                out.write("],\"bias\":"); vector(p.bias); out.write('}');
            }
            out.write("]}"); out.flush();
        } catch (IOException ex) { failed=true; throw new UncheckedIOException(ex); }
    }
    @Override public void close() throws IOException {
        try {
            out.write("]}"); out.close();
            if (started && !failed) Files.move(temporary, output, StandardCopyOption.REPLACE_EXISTING);
        } finally { Files.deleteIfExists(temporary); }
    }
    public static void main(String[] args) throws IOException {
        if (args.length != 2) throw new IllegalArgumentException("Usage: Save.RunWriter trusted-model.dat model.ncrun");
        var model = SaveNeuralNetwork.load(args[0]);
        try (var writer = new RunWriter(Path.of(args[1]), Path.of(args[0]).getFileName().toString(), model)) { writer.record(model,0,null); }
    }
}

