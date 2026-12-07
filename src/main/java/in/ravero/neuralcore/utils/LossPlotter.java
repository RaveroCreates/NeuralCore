package in.ravero.neuralcore.utils;

import javax.swing.*;
import java.awt.*;

public class LossPlotter extends JPanel {

    private final double[] lossValues;

    public LossPlotter(double[] lossValues) {
        this.lossValues = lossValues;
        setPreferredSize(new Dimension(800, 600));
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);

        Graphics2D g2 = (Graphics2D) g;
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        int width = getWidth();
        int height = getHeight();
        int padding = 60;
        int pointRadius = 4;

        // background
        g2.setColor(Color.BLACK);
        g2.fillRect(0, 0, width, height);

        // axes
        g2.setColor(Color.WHITE);
        g2.drawLine(padding, height - padding, width - padding, height - padding); // X-axis
        g2.drawLine(padding, padding, padding, height - padding); // Y-axis

        // find scaling
        double maxLoss = 0;
        for (double v : lossValues) if (v > maxLoss) maxLoss = v;

        int graphWidth = width - 2 * padding;
        int graphHeight = height - 2 * padding;

        // draw lines
        g2.setColor(Color.CYAN);
        for (int i = 0; i < lossValues.length - 1; i++) {
            int x1 = padding + (int) ((i / (double) (lossValues.length - 1)) * graphWidth);
            int y1 = height - padding - (int) ((lossValues[i] / maxLoss) * graphHeight);
            int x2 = padding + (int) (((i + 1) / (double) (lossValues.length - 1)) * graphWidth);
            int y2 = height - padding - (int) ((lossValues[i + 1] / maxLoss) * graphHeight);

            g2.drawLine(x1, y1, x2, y2);
            g2.fillOval(x1 - pointRadius / 2, y1 - pointRadius / 2, pointRadius, pointRadius);
        }

        // labels
        g2.setColor(Color.WHITE);
        g2.drawString("Epochs →", width / 2 - 20, height - 20);
        g2.rotate(-Math.PI / 2);
        g2.drawString("Loss", -height / 2 - 10, 20);
    }
}
