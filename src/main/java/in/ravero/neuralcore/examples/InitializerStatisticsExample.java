package in.ravero.neuralcore.examples;

import in.ravero.neuralcore.initializer.bias.Random;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.weight.normal.HeNormalInitialization;

public class InitializerStatisticsExample {
    public static void main(String[] args) throws InterruptedException {
        CompositeInitializer nnInitializer = new CompositeInitializer(
                new HeNormalInitialization(),
                new Random(25)
        );

        double[][] weights = nnInitializer.initializeWeight(999, 666, 333);
        double[] biases = nnInitializer.initializeBias(4);

        System.out.println("Initialized Weights:");
        for (double[] row : weights) {
            for (double weight : row) {
                System.out.printf("%.4f ", weight);
            }
            System.out.println();
        }

        System.out.println("\nInitialized Biases:");
        for (double bias : biases) {
            System.out.printf("%.4f ", bias);
        }

        // ======= Compute Mean and Std of Weights =======
        double weightSum = 0;
        int weightCount = 0;
        double minWeight = Double.MAX_VALUE, maxWeight = Double.MIN_VALUE;
        for (double[] row : weights) {
            for (double w : row) {
                weightSum += w;
                weightCount++;
                if (w < minWeight) minWeight = w;
                if (w > maxWeight) maxWeight = w;
            }
        }
        double weightMean = weightSum / weightCount;

        double varianceSum = 0;
        for (double[] row : weights) {
            for (double w : row) {
                varianceSum += Math.pow(w - weightMean, 2);
            }
        }
        double weightStd = Math.sqrt(varianceSum / weightCount);

        System.out.printf("\n\nWeights Stats → Mean: %.5f, Std: %.5f, Range: [%.5f, %.5f]\n",
                weightMean, weightStd, minWeight, maxWeight);

        // ======= Compute Mean of Biases =======
        double biasSum = 0;
        double minBias = Double.MAX_VALUE, maxBias = Double.MIN_VALUE;
        for (double b : biases) {
            biasSum += b;
            if (b < minBias) minBias = b;
            if (b > maxBias) maxBias = b;
        }
        double biasMean = biasSum / biases.length;

        System.out.printf("Biases Stats → Mean: %.5f, Range: [%.5f, %.5f]\n",
                biasMean, minBias, maxBias);
    }
}
