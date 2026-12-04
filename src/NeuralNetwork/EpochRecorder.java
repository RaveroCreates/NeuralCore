package NeuralNetwork;

/** Invoked before training and after each completed epoch. Copy parameters before returning. */
@FunctionalInterface
public interface EpochRecorder {
    void record(NeuralNetworkCore model, int epoch, Double trainingLoss);
}

