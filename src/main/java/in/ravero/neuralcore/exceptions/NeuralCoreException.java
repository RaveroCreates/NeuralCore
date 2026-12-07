package in.ravero.neuralcore.exceptions;

/** An actionable failure with its original cause and operation context. */
public class NeuralCoreException extends RuntimeException {
    private static final long serialVersionUID = 1L;
    public enum Code { CONFIGURATION, SHAPE, STATE, NUMERICAL, INITIALIZATION, ACTIVATION, LOSS, LEARNING_RATE, LAYER, NETWORK, TRAINING, PERSISTENCE, DATASET, INTERRUPTED }
    private final Code code;

    public NeuralCoreException(Code code, String message) { this(code, message, null); }
    public NeuralCoreException(Code code, String message, Throwable cause) {
        super(message, cause);
        this.code = code;
    }
    public Code getCode() { return code; }
    public Code getRootCode() {
        Code result = code;
        for (Throwable t = getCause(); t != null; t = t.getCause())
            if (t instanceof NeuralCoreException e) result = e.code;
        return result;
    }
    /** User-facing causal chain; printStackTrace() remains available for debugging. */
    public String diagnostic() {
        StringBuilder text = new StringBuilder();
        for (Throwable t = this; t != null; t = t.getCause()) {
            if (text.length() > 0) text.append("\n  Caused by: ");
            text.append(t instanceof NeuralCoreException e ? "[" + e.code + "]" : t.getClass().getSimpleName());
            text.append(" ").append(t.getMessage());
        }
        return text.toString();
    }
    public static NeuralCoreException error(Code code, String message) {
        return new NeuralCoreException(code, message);
    }
    public static NeuralCoreException context(Code code, String message, Throwable cause) {
        return new NeuralCoreException(code, message, cause);
    }
    public static void require(boolean valid, Code code, String message) {
        if (!valid) throw error(code, message);
    }
    public static void shape(double[] values, int size, String name) {
        require(values != null && values.length == size, Code.SHAPE,
                name + ": expected " + size + " values, got " + (values == null ? "null" : values.length));
    }
    public static void finite(double value, String name) {
        if (!Double.isFinite(value)) throw error(Code.NUMERICAL, name + " is not finite: " + value);
    }
    public static void vector(double[] values, String name) {
        require(values != null && values.length > 0, Code.SHAPE, name + " must not be null or empty");
        for (int i = 0; i < values.length; i++) {
            if (!Double.isFinite(values[i])) finite(values[i], name + "[" + i + "]");
        }
    }
    public static void pair(double[] expected, double[] derived, String name) {
        vector(expected, name + " expected");
        shape(derived, expected.length, name + " derived");
        vector(derived, name + " derived");
    }
    public static void learningRate(double rate) {
        require(Double.isFinite(rate) && rate >= 0, Code.LEARNING_RATE, "Learning rate must be finite and nonnegative, got " + rate);
    }
}
