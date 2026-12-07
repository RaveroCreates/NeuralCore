package in.ravero.neuralcore.examples;

import in.ravero.neuralcore.exceptions.NeuralCoreException;
import in.ravero.neuralcore.image.DatasetToBinary;
import in.ravero.neuralcore.image.ImageResize;
import in.ravero.neuralcore.core.NeuralNetworkCore;

import java.util.Arrays;

public class DatasetGeneratorExample {
    public static void main(String[] args) throws Exception {
        try {
            run(args);
        } catch (NeuralCoreException e) {
            System.err.println(e.diagnostic());
            System.exit(1);
        }
    }

    private static void run(String[] args) throws Exception {

        String fileName = "DataSet"; // Change this to your image folder


        // Step 1: Resize image to 32x32 grayscale
        ImageResize.createFromFolder(
                "D:\\Nerual Network\\"+fileName,
                "D:\\Nerual Network\\"+fileName+"GrayScale64",
                64, 64
        );

        // Step 2: Convert resized image into dataset format
        DatasetToBinary data = DatasetToBinary.createFromFolder(
                "D:\\Nerual Network\\"+fileName+"GrayScale64",
                64, 64
        );


        // Step 3: Print dataset info
        System.out.println("✅ Image successfully loaded into DatasetToBinary!");

        System.out.println("Input shape  : " + data.inputs.length + " × " + data.inputs[0].length);
        System.out.println("Target shape : " + data.targets.length);
        System.out.println("Labels       : " + Arrays.toString(data.labels));

    }
}
