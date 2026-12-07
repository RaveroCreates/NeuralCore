package in.ravero.neuralcore.initializer.weight;

import java.io.Serializable;

public interface WeightInitializer extends Serializable {
     double[][] initWeights(int fanIn,int size,int fanOut) throws InterruptedException;
}
