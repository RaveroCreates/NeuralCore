package NeuralNetwork.config;

import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
import NeuralNetwork.Initializer.CompositeInitializer;

/** Configuration for the output layer. A null activation selects the existing identity activation. */
public record OutputLayerConfig(int neurons, OutputActivationFunction activation,
                                CompositeInitializer initializer) {
}
