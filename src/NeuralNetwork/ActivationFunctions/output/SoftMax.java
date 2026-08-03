package NeuralNetwork.ActivationFunctions.output;

public class SoftMax implements OutputActivationFunction {
    @Override
    public double[] activate(double[] z) {
        double[] probability = new double[z.length];

        // Find max value in z to stabilize
        double maxZ = z[0];
        for (int i = 1; i < z.length; i++) {
            if (z[i] > maxZ) maxZ = z[i];
        }

        // Compute e^(z_i - maxZ) and sum
        double sum = 0.0;
        for (int i = 0; i < z.length; i++) {
            probability[i] = Math.exp(z[i] - maxZ);
            sum += probability[i];
        }

        // Normalize
        for (int i = 0; i < z.length; i++) {
            probability[i] /= sum;
        }

        return probability;
    }

    @Override
    public double[] derivative(double[] z, double[] activatedA) {
        throw new UnsupportedOperationException(
                "Softmax derivative is not element-wise. Use shortcut with CrossEntropy loss."
        );
    }
}
