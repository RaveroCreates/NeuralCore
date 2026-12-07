package in.ravero.neuralcore.activation.output;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

public class ONull implements OutputActivationFunction{

    @Override
    public double[] activate(double[] z) {
        vector(z, "ONull logits");
        return z;
    }

    @Override
    public double[] derivative(double[] z, double[] activatedA) {
        pair(z, activatedA, "ONull derivative");
        double[] derivatives = new double[z.length];
        for (int i = 0; i < z.length; i++) {
            derivatives[i] = 1.0;
        }
        return derivatives;
    }
}
