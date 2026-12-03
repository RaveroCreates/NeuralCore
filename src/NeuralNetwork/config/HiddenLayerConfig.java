package NeuralNetwork.config;

import NeuralNetwork.ActivationFunctions.hidden.HiddenActivationFunction;
import NeuralNetwork.Initializer.CompositeInitializer;

/** Configuration for one dense hidden layer. Validated with layer context by NeuralNetworkCore. */
public record HiddenLayerConfig(int neurons, HiddenActivationFunction activation,
                                CompositeInitializer initializer) {
}
