# NeuralCore error handling

NeuralCore throws `NeuralCoreException` (an unchecked Java exception) for runtime failures. The `Code` enum distinguishes configuration, shape, state, numerical, initialization, activation, loss, learning rate, layer, network, training, persistence, dataset and interruption errors. `getCode()` describes the current operation; `getRootCode()` identifies the deepest classified failure. `getCause()` and `printStackTrace()` retain the original exception and stack traces. No `System.exit()` is called by the library.

```java
import NeuralNetwork.exceptions.NeuralCoreException;

try {
    model.train(inputs, targets, 100, schedule, 0.01);
} catch (NeuralCoreException e) {
    System.err.println(e.diagnostic());
    // Handle the failure in your application, or rethrow e.
}
```

Example: `[TRAINING] Epoch 1/100, sample 3/20 failed` followed by the forward/gradient/layer context and the original exception. `SHAPE` errors include expected and actual sizes; numeric errors identify non-finite values; file errors include the path and underlying I/O failure. Shape checks apply at component boundaries. Scalar activations remain independent, with finite-value checks at their own boundary and layer context added by the caller. Custom component failures retain the custom exception as the cause.

- Valid inputs, target shapes and custom initializer outputs must match layer sizes. Probability losses require values in [0,1]. The existing Softmax + CrossEntropy shortcut requires normalized targets. Non-finite activations, losses, gradients, learning rates and parameter updates fail explicitly rather than propagating NaN or infinity.
- Training is **not transactional**: samples completed before an error, and parameters updated before a numerical failure, are not rolled back. Run a fresh successful forward pass before calculating gradients again. Initializer interruption preserves the thread's interrupt flag; the network wraps it with context. The original checked `InterruptedException` declarations are retained.
- CSV output is opt-in through `model.exportCsvSnapshot()` or `model.exportCsvSnapshot(Path directory)`. Construction, forward passes and training never write CSVs. Explicit exports create missing directories, capture current parameters, and propagate I/O failures with paths and causes.
- `SaveNeuralNetwork.save()` still returns `true` on success; `load()` returns the model. Both now throw rather than return `false`/`null` on failure. Dataset and image helpers also report errors instead of silently skipping unreadable images. Load only trusted Java-serialized data. Existing serialized model compatibility is targeted to the pre-change commit, not guaranteed for all historical revisions.
- Loss/activation formulas and the initializer interface have not been changed. The previous sigmoid/BCE saturation and cross-entropy derivative limitations are not repaired by exception handling. The current output-expansion restriction remains explicit. Experimental/commented metadata parsers in `zzzzzzzzzzz` are not part of the supported engine path.

## Run the exception-flow tests (Java 21+)

From the repository root, compile the engine and test in a disposable working directory:

```sh
mkdir -p /tmp/neuralcore-test/classes
javac -d /tmp/neuralcore-test/classes $(find src/NeuralNetwork src/Save src/ImageResizer -name '*.java') tests/ExceptionFlowTest.java tests/GradientRegressionTest.java tests/PerformanceRegressionTest.java
(cd /tmp/neuralcore-test && java -cp classes ExceptionFlowTest && java -cp classes GradientRegressionTest && java -cp classes PerformanceRegressionTest)
```

The `Model` and `DataSetGenerator` example applications print the complete diagnostic once and exit with a nonzero status on engine errors. The library itself never terminates the process.
