package Save;

import NeuralNetwork.*;
import NeuralNetwork.config.*;
import NeuralNetwork.ActivationFunctions.hidden.*;
import NeuralNetwork.ActivationFunctions.output.*;
import NeuralNetwork.Initializer.*;
import NeuralNetwork.Initializer.Weight.WeightInitializer;
import NeuralNetwork.Initializer.Weight.Uniform.*;
import NeuralNetwork.Initializer.Weight.Normal.*;
import NeuralNetwork.Initializer.Bias.*;
import NeuralNetwork.LearningRate.*;
import NeuralNetwork.lossfunction.*;
import java.nio.file.*;
import java.util.*;

/** Offline runner: all numerical training is delegated to NeuralNetworkCore. */
public final class KaggleTrain {
    private static CompositeInitializer initializer(Properties p, String key) {
        WeightInitializer w = switch(p.getProperty(key+".weight","xavier_uniform")) {
            case "he_uniform" -> new HeInitialization();
            case "he_normal" -> new HeNormalInitialization();
            case "xavier_uniform" -> new XavierInitialization();
            case "xavier_normal" -> new XavierNormalInitialization();
            case "random_uniform" -> new RandomInitialization();
            case "random_normal" -> new RandomNormalInitialization();
            default -> throw new IllegalArgumentException("Unknown weight initializer");
        };
        BiasInitializer b = switch(p.getProperty(key+".bias","zero")) {
            case "zero" -> new ZeroInitializer();
            case "small" -> new SmallConstantInitialization();
            case "constant" -> new NeuralNetwork.Initializer.Bias.Random(Double.parseDouble(p.getProperty(key+".biasValue")));
            default -> throw new IllegalArgumentException("Unknown bias initializer");
        };
        return new CompositeInitializer(w,b);
    }
    private static HiddenActivationFunction hidden(String kind) {
        return switch(kind) {
            case "relu" -> new Relu();
            case "leaky_relu" -> new LeakyRelu();
            case "sigmoid" -> new Sigmoid();
            case "linear" -> new NeuralNetwork.ActivationFunctions.hidden.Null();
            default -> throw new IllegalArgumentException("Unknown hidden activation");
        };
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=7 && args.length!=8) throw new IllegalArgumentException("rows.csv classes hiddenWidths epochs batch learningRate output.ncrun [studio.properties]");
        Properties p = new Properties();
        if(args.length==8) try(var in=Files.newInputStream(Path.of(args[7]))){p.load(in);}
        List<String> rows=Files.readAllLines(Path.of(args[0]));
        int classes=Integer.parseInt(args[1]), epochs=Integer.parseInt(args[3]), batch=Integer.parseInt(args[4]);
        double[][] x=new double[rows.size()][], y=new double[rows.size()][classes];
        for(int i=0;i<rows.size();i++){
            String[] fields=rows.get(i).split(",");
            x[i]=new double[fields.length-1];
            for(int j=0;j<x[i].length;j++)x[i][j]=Double.parseDouble(fields[j]);
            y[i][Integer.parseInt(fields[fields.length-1])]=1;
        }
        int[] widths=args[2].isBlank()?new int[0]:Arrays.stream(args[2].split(",")).mapToInt(Integer::parseInt).toArray();
        HiddenLayerConfig[] layers=new HiddenLayerConfig[widths.length];
        for(int i=0;i<widths.length;i++){
            String key="layer."+i;
            layers[i]=new HiddenLayerConfig(widths[i],hidden(p.getProperty(key+".activation","relu")),initializer(p,key));
        }
        OutputActivationFunction output=switch(p.getProperty("output.activation","softmax")){
            case "softmax" -> new SoftMax();
            case "sigmoid" -> new OSigmoid();
            case "linear" -> new ONull();
            default -> throw new IllegalArgumentException("Unknown output activation");
        };
        LossFunction loss=switch(p.getProperty("loss","cross_entropy")){
            case "cross_entropy" -> new CrossEntropy();
            case "binary_cross_entropy" -> new BCrossEntropy();
            case "mse" -> new MeanSquareMethod();
            default -> throw new IllegalArgumentException("Unknown loss");
        };
        LearningRateInterface schedule=switch(p.getProperty("schedule","constant")){
            case "constant" -> new Constant();
            case "step" -> new StepDecay(Integer.parseInt(p.getProperty("stepSize")),Double.parseDouble(p.getProperty("factor")));
            case "exponential" -> new ExponentialDecay(Double.parseDouble(p.getProperty("decay")));
            case "polynomial" -> {var d=new PolynomialDecay(Double.parseDouble(p.getProperty("power")));d.maxEpoch=epochs;yield d;}
            default -> throw new IllegalArgumentException("Unknown schedule");
        };
        int workers=Integer.parseInt(p.getProperty("workers","1")), checkpoint=Integer.parseInt(p.getProperty("checkpoint","1"));
        var model=new NeuralNetworkCore(x[0].length,layers,new OutputLayerConfig(classes,output,initializer(p,"output")),loss);
        try(var writer=new RunWriter(Path.of(args[6]),"Kaggle run",model)){
            model.train(x,y,epochs,schedule,Double.parseDouble(args[5]),batch,workers,(m,e,l)->{
                if(e==0 || e==epochs || e%checkpoint==0) writer.record(m,e,l);
                if(l!=null) System.out.println("epoch="+e+" loss="+l);
            });
        }
    }
}
