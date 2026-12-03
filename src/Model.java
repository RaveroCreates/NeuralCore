import NeuralNetwork.exceptions.NeuralCoreException;
import ImageResizer.DatasetToBinary;
import NeuralNetwork.ActivationFunctions.hidden.LeakyRelu;
import NeuralNetwork.ActivationFunctions.output.OSigmoid;
import NeuralNetwork.Initializer.Bias.ZeroInitializer;
import NeuralNetwork.Initializer.CompositeInitializer;
import NeuralNetwork.Initializer.Weight.Uniform.HeInitialization;
import NeuralNetwork.LearningRate.Constant;
import NeuralNetwork.NeuralNetworkCore;
import NeuralNetwork.lossfunction.MeanSquareMethod;
import Save.SaveNeuralNetwork;
import utils.LossPlotter;

public class Model {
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