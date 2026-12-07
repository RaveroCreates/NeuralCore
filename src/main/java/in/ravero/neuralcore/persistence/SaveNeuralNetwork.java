package in.ravero.neuralcore.persistence;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import static in.ravero.neuralcore.exceptions.NeuralCoreException.*;
import java.io.*;

public class SaveNeuralNetwork {
    public static boolean save(NeuralNetworkCore nn, String filePath) {
        require(nn != null && filePath != null && !filePath.isBlank(), Code.CONFIGURATION, "Model and save path are required");
        try (ObjectOutputStream out = new ObjectOutputStream(new FileOutputStream(filePath))) {
            out.writeObject(nn);
            return true;
        } catch (IOException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot save model to " + filePath, e);
        }
    }
    /** Load only trusted serialized models. */
    public static NeuralNetworkCore load(String filePath) {
        require(filePath != null && !filePath.isBlank(), Code.CONFIGURATION, "Model load path is required");
        try (ObjectInputStream in = new ObjectInputStream(new FileInputStream(filePath))) {
            Object value = in.readObject();
            require(value instanceof NeuralNetworkCore, Code.PERSISTENCE, "File does not contain a NeuralCore model: " + filePath);
            return (NeuralNetworkCore) value;
        } catch (IOException | ClassNotFoundException | SecurityException e) {
            throw context(Code.PERSISTENCE, "Cannot load model from " + filePath, e);
        }
    }
}
