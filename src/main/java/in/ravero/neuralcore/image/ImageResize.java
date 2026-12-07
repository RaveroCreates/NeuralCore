package in.ravero.neuralcore.image;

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
        File dataset = new File(inputImagePath);
        File outputDataset = new File(outputImagePath);

        if (!dataset.exists() || !dataset.isDirectory()) {
            System.out.println("❌ Dataset folder not found: " + dataset.getAbsolutePath());
            return false;
        }

        if (!outputDataset.exists()) {
            outputDataset.mkdirs();
        }

        for (File classDir : Objects.requireNonNull(dataset.listFiles(File::isDirectory))) {
            String className = classDir.getName();
            File outputClassDir = new File(outputDataset, className);
            outputClassDir.mkdirs();

            System.out.println("Processing class: " + className);

            for (File imgFile : Objects.requireNonNull(classDir.listFiles((dir, name) ->
                    name.toLowerCase().endsWith(".jpg") ||
                            name.toLowerCase().endsWith(".jpeg") ||
                            name.toLowerCase().endsWith(".png")))) {

                try {
                    BufferedImage original = ImageIO.read(imgFile);
                    if (original == null) {
                        System.out.println("⚠️ Skipping invalid image: " + imgFile.getName());
                        continue;
                    }

                    BufferedImage grayResized = new BufferedImage(
                            scaledWidth, scaledHeight, BufferedImage.TYPE_BYTE_GRAY);
                    Graphics2D g = grayResized.createGraphics();
                    g.drawImage(original, 0, 0, scaledWidth, scaledHeight, null);
                    g.dispose();

                    File outputFile = new File(outputClassDir, imgFile.getName());
                    ImageIO.write(grayResized, "jpg", outputFile);
                    System.out.println("✅ Saved: " + outputFile.getAbsolutePath());

                } catch (IOException e) {
                    System.out.println("⚠️ Error processing: " + imgFile.getName());
                    e.printStackTrace();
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
        File imgFile = new File(imagePath);
        if (!imgFile.exists() || !imgFile.isFile()) {
            throw new RuntimeException("❌ Image file not found: " + imgFile.getAbsolutePath());
        }

        File parent = new File(outputImagePath).getParentFile();
        if (parent != null) parent.mkdirs();

        try {
            BufferedImage img = ImageIO.read(imgFile);
            if (img == null) {
                throw new RuntimeException("❌ Invalid image file: " + imgFile.getName());
            }

            BufferedImage gray = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D g = gray.createGraphics();
            g.drawImage(img, 0, 0, width, height, null);
            g.dispose();

            boolean ok = ImageIO.write(gray, "jpg", new File(outputImagePath));
            if (!ok)
                System.out.println("⚠️ ImageIO.write returned false for: " + outputImagePath);
            else
                System.out.println("✅ Saved resized image: " + outputImagePath);

        } catch (IOException e) {
            throw new RuntimeException("⚠️ Error converting image: " + e.getMessage(), e);
        }
    }
}
