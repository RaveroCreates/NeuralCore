# Phase 1: disk-free training and initialization

Network construction, forward propagation and training no longer write debug CSV files. Weight initialization no longer sleeps or prints raw parameter data. Initializer cancellation still checks the thread interrupt flag. The learning equations and configurable component interfaces remain unchanged.

## Explicit CSV snapshots

```java
import java.nio.file.Path;

model.exportCsvSnapshot(); // Legacy data/ directory layout
model.exportCsvSnapshot(Path.of("snapshots", "run-001"));
```

A snapshot exports the **current** weights and biases for every trainable layer, and the most recently accepted input if one is available. The layout is `Weights/hiddenLayer1.csv`, `Bias/hiddenLayer1.csv`, `Weights/outputLayer.csv`, `Bias/outputLayer.csv`, and `Input/inputLayer.csv` (when available). The first dimension of each weight CSV is the previous layer; columns are current-layer neurons. Export is synchronous and not transactional: an I/O failure may leave a partially written snapshot. Export outside training, use a fresh directory for each snapshot to avoid overwrites or stale files, and do not share a model across concurrent threads. For a single layer, `exportCsv(weightsPath, biasPath)` is also available; `inputLayer.exportCsv(path)` exports an accepted input.

The existing `SaveNeuralNetwork.save(model, path)` and `.load(path)` binary model persistence methods are unchanged. CSV is intended for inspection, not as a complete resumable training checkpoint. Existing CSVs are not deleted or updated automatically. Epoch loss messages remain available through the existing training API.

## Test

Run the Java 21+ commands in [exception-handling.md](exception-handling.md) from a fresh temporary working directory. `PerformanceRegressionTest` verifies that normal training does not depend on CSV output, snapshots match live parameters, binary save/load still works, errors propagate correctly, and both initializer families preserve interruption and Xavier distributions.

## Benchmark

Compile `src/test/java/in/ravero/neuralcore/regression/PerformanceBenchmark.java` with the engine and run it with Java 21 in a disposable directory. The default mode measures three runs of 10,000 training samples (after 1,000 warm-up samples per run), using the same seeded 3 -> 6 -> 1 XOR network. The `initializers` argument measures Xavier initialization for 128 x 128 weight matrices. Compare the same benchmark against the prior revision to measure the effect of removing CSV I/O and artificial delays. Results vary with hardware, filesystem and JVM warm-up.

Measured in the development environment:

| Operation | Previous revision | Phase 1 |
| --- | ---: | ---: |
| Training, median of 3 | 1.287287 s | 0.057812 s |
| Xavier uniform | 5.021186 s | 0.016625 s |
| Xavier normal | 10.011049 s | 0.003302 s |

Both training revisions reported the same final loss: `0.000305612066343`.
