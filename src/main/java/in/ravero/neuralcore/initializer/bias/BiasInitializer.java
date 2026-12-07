package in.ravero.neuralcore.initializer.bias;

import java.io.Serial;
import java.io.Serializable;

public interface BiasInitializer extends Serializable {
   double[] initBiases(int size);
}
