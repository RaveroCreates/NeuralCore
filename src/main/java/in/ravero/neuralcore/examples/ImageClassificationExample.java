package in.ravero.neuralcore.examples;

import in.ravero.neuralcore.exceptions.NeuralCoreException;
import in.ravero.neuralcore.image.DatasetToBinary;
import in.ravero.neuralcore.activation.hidden.LeakyRelu;
import in.ravero.neuralcore.activation.output.OSigmoid;
import in.ravero.neuralcore.initializer.bias.ZeroInitializer;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.HeInitialization;
import in.ravero.neuralcore.learningrate.Constant;
import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.loss.MeanSquareMethod;
import in.ravero.neuralcore.persistence.SaveNeuralNetwork;
import in.ravero.neuralcore.utils.LossPlotter;

public class ImageClassificationExample {
    public static void main(String[] args) throws InterruptedException {
        try {
            run(args);
        } catch (NeuralCoreException e) {
            System.err.println(e.diagnostic());
            System.exit(1);
        }
    }

    private static void run(String[] args) throws InterruptedException {
        NeuralNetworkCore nn = new NeuralNetworkCore(
                1024,
                new int[]{128, 64}, new LeakyRelu(), new CompositeInitializer(new HeInitialization(),new ZeroInitializer()),
                3,new OSigmoid(), new CompositeInitializer(new HeInitialization(),new ZeroInitializer()),
                new MeanSquareMethod()
        );
        System.out.println(nn);

        DatasetToBinary data = DatasetToBinary.load("dataset.dat");
        System.out.println("✅ Dataset loaded successfully!");

        double[][] input = data.inputs();
        double[][] target = data.targets();

        double[] loss=nn.train(input, target, 1000, new Constant(), 0.01);

        javax.swing.SwingUtilities.invokeLater(() -> {
            javax.swing.JFrame frame = new javax.swing.JFrame("Training Loss Curve");
            frame.setDefaultCloseOperation(javax.swing.JFrame.EXIT_ON_CLOSE);
            frame.add(new LossPlotter(loss));
            frame.pack();
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });

        SaveNeuralNetwork.save(nn,"D:\\Nerual Network\\Model2.dat");
        System.out.println("GG");


    }
}