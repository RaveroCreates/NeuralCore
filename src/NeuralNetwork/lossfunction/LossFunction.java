package NeuralNetwork.lossfunction;

import java.io.Serializable;

public interface LossFunction  extends Serializable {
    double loss(double[] expected, double[] derived);        // total loss
    double[] derivative(double[] expected, double[] derived);// dC/da
}
