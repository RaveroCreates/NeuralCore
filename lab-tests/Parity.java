import NeuralNetwork.*;
import NeuralNetwork.ActivationFunctions.hidden.Relu;
import NeuralNetwork.ActivationFunctions.output.ONull;
import NeuralNetwork.Initializer.*;
import NeuralNetwork.Initializer.Weight.Uniform.XavierInitialization;
import NeuralNetwork.Initializer.Bias.ZeroInitializer;
import NeuralNetwork.lossfunction.MeanSquareMethod;
import NeuralNetwork.LearningRate.Constant;
import Save.*;
import java.nio.file.*;
import java.util.*;
public class Parity {
    public static void main(String[] args) throws Exception {
        var init=new CompositeInitializer(new XavierInitialization(),new ZeroInitializer());
        var m=new NeuralNetworkCore(2,new int[]{2},new Relu(),init,1,new ONull(),init,new MeanSquareMethod());
        m.hiddenLayers.get(0).weights=new double[][]{{1,-.5},{.5,-1}};
        m.hiddenLayers.get(0).bias=new double[]{.5,.5};
        m.outputLayer.weights=new double[][]{{2},{-1}};
        m.outputLayer.bias=new double[]{.25};
        m.setLabels(new String[]{"value"});
        Path d=Path.of(args[0]);
        SaveNeuralNetwork.save(m,d.resolve("trusted.dat").toString());
        RunWriter.main(new String[]{d.resolve("trusted.dat").toString(),d.resolve("converted.ncrun").toString()});
        var x=new double[][]{{2,-1}};var y=new double[][]{{2}};
        double prediction=m.forward(x[0])[0];m.generateDelta(y[0]);
        String expected="{\"prediction\":"+prediction+",\"delta\":["+Arrays.toString(m.hiddenLayers.get(0).getDelta())+","+Arrays.toString(m.outputLayer.getDelta())+"]}";
        Files.writeString(d.resolve("java-reference.json"),expected);
        try(var writer=new RunWriter(d.resolve("java.ncrun"),"Java reference",m)){m.train(x,y,1,new Constant(),.1,writer);}
    }
}

