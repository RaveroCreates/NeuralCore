package zzzzzzzzzzz;

import NeuralNetwork.ActivationFunctions.hidden.LeakyRelu;
import NeuralNetwork.ActivationFunctions.output.OSigmoid;
import NeuralNetwork.Initializer.Bias.ZeroInitializer;
import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.Initializer.Weight.Uniform.HeInitialization;
import NeuralNetwork.LearningRate.Constant;
import NeuralNetwork.NeuralNetworkCore;
import NeuralNetwork.lossfunction.MeanSquareMethod;
import utils.LossPlotter;

public class Main {
    static void main(String[] args) throws InterruptedException {

        NeuralNetworkCore nn = new NeuralNetworkCore(
                2,                                 // Input size
                new int[]{4},                      // Hidden layer sizes
                new LeakyRelu(),                     // Hidden activation
                new CompositeInitializer(new HeInitialization(), new ZeroInitializer()),

                1,                                 // Output size
                new OSigmoid(),                    // Output activation
                new CompositeInitializer(new HeInitialization(), new ZeroInitializer()),

                new MeanSquareMethod()           // Loss function
        );

        double[][] inputs = {
                {0, 0},
                {0, 1},
                {1, 0},
                {1, 1}
        };

        double[][] targets = {
                {0},
                {1},
                {1},
                {0}
        };

        double[] loss=nn.train(inputs, targets, 25000, new Constant(), 0.01);

        javax.swing.SwingUtilities.invokeLater(() -> {
            javax.swing.JFrame frame = new javax.swing.JFrame("Training Loss Curve");
            frame.setDefaultCloseOperation(javax.swing.JFrame.EXIT_ON_CLOSE);
            frame.add(new LossPlotter(loss));
            frame.pack();
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });


        System.out.println("Training complete!");
        for (double[] input : inputs) {
            double[] output = nn.forward(input);
            System.out.println("Input: " + java.util.Arrays.toString(input) +
                    " → Output: " + java.util.Arrays.toString(output));
        }
    }
}
