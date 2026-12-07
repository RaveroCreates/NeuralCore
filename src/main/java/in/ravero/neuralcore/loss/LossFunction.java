package in.ravero.neuralcore.loss;

import java.io.Serializable;

public interface LossFunction  extends Serializable {
    double loss(double[] expected, double[] derived);        // total loss
    double[] derivative(double[] expected, double[] derived);// dC/da
}
