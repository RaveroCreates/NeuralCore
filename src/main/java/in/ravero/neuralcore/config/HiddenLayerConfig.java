package in.ravero.neuralcore.config;

import in.ravero.neuralcore.activation.hidden.HiddenActivationFunction;
import in.ravero.neuralcore.initializer.CompositeInitializer;

/** Configuration for one dense hidden layer. Validated with layer context by NeuralNetworkCore. */
public record HiddenLayerConfig(int neurons, HiddenActivationFunction activation,
                                CompositeInitializer initializer) {
}
