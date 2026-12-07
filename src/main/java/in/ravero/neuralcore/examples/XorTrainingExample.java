package in.ravero.neuralcore.examples;

import in.ravero.neuralcore.activation.hidden.LeakyRelu;
import in.ravero.neuralcore.activation.output.OSigmoid;
import in.ravero.neuralcore.initializer.bias.ZeroInitializer;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.HeInitialization;
import in.ravero.neuralcore.learningrate.Constant;
import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.loss.MeanSquareMethod;
import in.ravero.neuralcore.utils.LossPlotter;

public class XorTrainingExample {
    public static void main(String[] args) throws InterruptedException {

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
