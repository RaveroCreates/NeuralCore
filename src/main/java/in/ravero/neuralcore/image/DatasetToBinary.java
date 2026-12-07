package in.ravero.neuralcore.image;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.*;
import java.util.ArrayList;
import java.util.HashMap;

public class DatasetToBinary implements Serializable {
    private static final long serialVersionUID = 6727331644930390522L;

    static int count=0;

    public double[][] inputs;   // Flattened image pixels
    public double[][] targets;  // One-hot encoded labels
    public String[] labels;     // Label names in order

    /**
     * 🔹 Converts a dataset folder (with class subfolders) into numeric data.
     */
    public static DatasetToBinary createFromFolder(String folderPath, int width, int height) throws Exception {
        require(folderPath != null && !folderPath.isBlank(), Code.DATASET, "Dataset folder path is required");
        File baseDir = new File(folderPath);
        File[] classDirs = baseDir.listFiles(File::isDirectory);

        if (classDirs == null || classDirs.length == 0) {
            throw error(Code.DATASET, "❌ No class folders found in: " + folderPath);
        }

        ArrayList<double[]> inputsList = new ArrayList<>();
        ArrayList<double[]> targetsList = new ArrayList<>();
        String[] labels = new String[classDirs.length];
        HashMap<String, Integer> labelToIndex = new HashMap<>();

        // Assign class indices
        for (int i = 0; i < classDirs.length; i++) {
            labels[i] = classDirs[i].getName();
            labelToIndex.put(labels[i], i);
        }

        // Loop over each class folder
        for (File classDir : classDirs) {
            int labelIndex = labelToIndex.get(classDir.getName());
            double[] target = new double[classDirs.length];
            target[labelIndex] = 1.0;

            File[] images = classDir.listFiles((dir, name) ->
                    name.toLowerCase().endsWith(".jpg") ||
                            name.toLowerCase().endsWith(".png") ||
                            name.toLowerCase().endsWith(".jpeg"));

            require(images != null, Code.DATASET, "Cannot list images in " + classDir);

            for (File imgFile : images) {
                BufferedImage img = readImage(imgFile);
                require(img != null, Code.DATASET, "Unreadable image: " + imgFile);

                double[] pixels = imageToPixels(img, width, height);
                inputsList.add(pixels);
                targetsList.add(target.clone());
            }
        }

        require(!inputsList.isEmpty(), Code.DATASET, "No readable images in " + folderPath);
        DatasetToBinary dataset = new DatasetToBinary();
        dataset.inputs = inputsList.toArray(new double[0][]);
        dataset.targets = targetsList.toArray(new double[0][]);
        dataset.labels = labels;

        System.out.println("📦 Loaded " + dataset.inputs.length + " images across " + labels.length + " classes.");
        dataset.save("dataset"+count++ +".dat");
        return dataset;
    }

    /**
     * 🔹 Converts a single image file into a dataset with one input sample.
     */
    public static DatasetToBinary createFromSingleImage(String imagePath, int width, int height) throws Exception {
        require(imagePath != null && !imagePath.isBlank(), Code.DATASET, "Image path is required");
        File imgFile = new File(imagePath);

        if (!imgFile.exists() || !imgFile.isFile()) {
            throw error(Code.DATASET, "❌ Image file not found: " + imgFile.getAbsolutePath());
        }

        BufferedImage img = readImage(imgFile);
        if (img == null) {
            throw error(Code.DATASET, "⚠️ Invalid or unreadable image: " + imagePath);
        }

        double[] pixels = imageToPixels(img, width, height);

        DatasetToBinary dataset = new DatasetToBinary();
        dataset.inputs = new double[][]{pixels};
        dataset.targets = new double[0][0]; // no target for single image
        dataset.labels = new String[]{"unknown"};

        System.out.println("📸 Loaded single image: " + imgFile.getName() + " (" + width + "x" + height + ")");
        dataset.save("image"+ count++ +".dat");
        return dataset;
    }

    /**
     * 🔹 Helper to convert BufferedImage → normalized pixel array.
     */
    private static double[] imageToPixels(BufferedImage img, int width, int height) {
        require(width > 0 && height > 0 && (long)width * height <= Integer.MAX_VALUE, Code.DATASET, "Invalid image dimensions: " + width + " x " + height);
        BufferedImage gray = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        gray.getGraphics().drawImage(img, 0, 0, width, height, null);

        double[] pixels = new double[width * height];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int grayValue = gray.getRaster().getSample(x, y, 0); // FIXED
                pixels[y * width + x] = grayValue / 255.0;
            }
        }
        return pixels;
    }


    /**
     * 🔹 Save dataset object to binary file (.dat)
     */
    public void save(String fileName) {
        require(fileName != null && !fileName.isBlank(), Code.PERSISTENCE, "Dataset save path is required");
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(fileName))) {
            oos.writeObject(this);
            System.out.println("💾 Dataset saved to: " + fileName);
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot save dataset to " + fileName, e);
        }
    }

    /**
     * 🔹 Load dataset object from file (.dat)
     */
    public static DatasetToBinary load(String fileName) {
        require(fileName != null && !fileName.isBlank(), Code.PERSISTENCE, "Dataset load path is required");
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(fileName))) {
            Object value = ois.readObject();
            require(value instanceof DatasetToBinary, Code.PERSISTENCE, "File does not contain a dataset: " + fileName);
            DatasetToBinary ds = (DatasetToBinary) value;
            System.out.println("📂 Dataset loaded from: " + fileName);
            return ds;
        } catch (IOException | ClassNotFoundException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot load dataset from " + fileName, e);
        }
    }

    private static BufferedImage readImage(File file) {
        try { return ImageIO.read(file); }
        catch (IOException | SecurityException e) { throw context(Code.DATASET, "Cannot read image " + file, e); }
    }

    // Accessors
    public double[][] inputs() { return inputs; }
    public double[][] targets() { return targets; }
    public String[] getLabels() { return labels;  }
}
