package NeuralNetwork.Initializer.Bias;

import java.io.Serial;
import java.io.Serializable;

public interface BiasInitializer extends Serializable {
   double[] initBiases(int size);
}
