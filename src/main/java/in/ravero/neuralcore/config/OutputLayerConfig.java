package in.ravero.neuralcore.config;

import in.ravero.neuralcore.activation.output.OutputActivationFunction;
import in.ravero.neuralcore.initializer.CompositeInitializer;

/** Configuration for the output layer. A null activation selects the existing identity activation. */
public record OutputLayerConfig(int neurons, OutputActivationFunction activation,
                                CompositeInitializer initializer) {
}
