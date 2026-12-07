package in.ravero.neuralcore.image;

import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Objects;

public class ImageResize {

    /**
     * 🔹 Resize all images in a dataset folder with class subfolders
     */
    public static boolean createFromFolder(String inputImagePath, String outputImagePath,
                                           int scaledWidth, int scaledHeight) {
        require(inputImagePath != null && outputImagePath != null, Code.DATASET, "Input and output directory paths are required");
        require(scaledWidth > 0 && scaledHeight > 0, Code.DATASET, "Image dimensions must be positive");
        File dataset = new File(inputImagePath);
        File outputDataset = new File(outputImagePath);

        if (!dataset.exists() || !dataset.isDirectory()) {
            throw error(Code.DATASET, "Dataset folder not found: " + dataset.getAbsolutePath());
        }

        if (!outputDataset.isDirectory()) {
            require(outputDataset.mkdirs() || outputDataset.isDirectory(), Code.PERSISTENCE, "Cannot create directory " + outputDataset);
        }

        for (File classDir : list(dataset, File::isDirectory)) {
            String className = classDir.getName();
            File outputClassDir = new File(outputDataset, className);
            require(outputClassDir.mkdirs() || outputClassDir.isDirectory(), Code.PERSISTENCE, "Cannot create directory " + outputClassDir);

            System.out.println("Processing class: " + className);

            for (File imgFile : list(classDir, (dir, name) ->
                    name.toLowerCase().endsWith(".jpg") ||
                            name.toLowerCase().endsWith(".jpeg") ||
                            name.toLowerCase().endsWith(".png"))) {

                try {
                    BufferedImage original = ImageIO.read(imgFile);
                    if (original == null) {
                        throw error(Code.DATASET, "Invalid image: " + imgFile);
                    }

                    BufferedImage grayResized = new BufferedImage(
                            scaledWidth, scaledHeight, BufferedImage.TYPE_BYTE_GRAY);
                    Graphics2D g = grayResized.createGraphics();
                    g.drawImage(original, 0, 0, scaledWidth, scaledHeight, null);
                    g.dispose();

                    File outputFile = new File(outputClassDir, imgFile.getName());
                    require(ImageIO.write(grayResized, "jpg", outputFile), Code.PERSISTENCE, "No image writer available for " + outputFile);
                    System.out.println("✅ Saved: " + outputFile.getAbsolutePath());

                } catch (IOException | SecurityException e) {
                    throw context(Code.DATASET, "Cannot resize image " + imgFile, e);
                }
            }
        }

        System.out.println("🎉 All images resized to " + scaledWidth + "×" + scaledHeight + " grayscale!");
        return true;
    }

    /**
     * 🔹 Resize a single image to grayscale (viewable image only)
     */
    public static void createFromSingleImage(String imagePath, String outputImagePath,
                                             int width, int height) {
        require(imagePath != null && outputImagePath != null, Code.DATASET, "Input and output image paths are required");
        require(width > 0 && height > 0, Code.DATASET, "Image dimensions must be positive");
        File imgFile = new File(imagePath);
        if (!imgFile.exists() || !imgFile.isFile()) {
            throw error(Code.DATASET, "Image file not found: " + imgFile.getAbsolutePath());
        }

        File parent = new File(outputImagePath).getParentFile();
        if (parent != null) require(parent.mkdirs() || parent.isDirectory(), Code.PERSISTENCE, "Cannot create directory " + parent);

        try {
            BufferedImage img = ImageIO.read(imgFile);
            if (img == null) {
                throw error(Code.DATASET, "Invalid image file: " + imgFile.getName());
            }

            BufferedImage gray = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D g = gray.createGraphics();
            g.drawImage(img, 0, 0, width, height, null);
            g.dispose();

            boolean ok = ImageIO.write(gray, "jpg", new File(outputImagePath));
            if (!ok)
                throw error(Code.PERSISTENCE, "No image writer available for " + outputImagePath);
            else
                System.out.println("✅ Saved resized image: " + outputImagePath);

        } catch (IOException | SecurityException e) {
            throw context(Code.DATASET, "Cannot resize image " + imagePath, e);
        }
    }
    private static File[] list(File dir, java.io.FileFilter filter) {
        File[] files = dir.listFiles(filter);
        require(files != null, Code.DATASET, "Cannot list directory " + dir);
        return files;
    }
    private static File[] list(File dir, java.io.FilenameFilter filter) {
        File[] files = dir.listFiles(filter);
        require(files != null, Code.DATASET, "Cannot list directory " + dir);
        return files;
    }
}
