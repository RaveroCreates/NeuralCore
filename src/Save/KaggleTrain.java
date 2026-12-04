package Save;

import NeuralNetwork.*;
import NeuralNetwork.config.*;
import NeuralNetwork.ActivationFunctions.hidden.*;
import NeuralNetwork.ActivationFunctions.output.SoftMax;
import NeuralNetwork.Initializer.*;
import NeuralNetwork.Initializer.Weight.Uniform.XavierInitialization;
import NeuralNetwork.Initializer.Bias.ZeroInitializer;
import NeuralNetwork.LearningRate.Constant;
import NeuralNetwork.lossfunction.CrossEntropy;
import java.nio.file.*;
import java.util.*;

/** Reads preprocessed numeric rows: features followed by a zero-based class index. */
public final class KaggleTrain {
    public static void main(String[] args) throws Exception {
        if(args.length!=7) throw new IllegalArgumentException("rows.csv classes hiddenWidths epochs batch learningRate output.ncrun");
        List<String> rows=Files.readAllLines(Path.of(args[0]));
        int classes=Integer.parseInt(args[1]);
        double[][] x=new double[rows.size()][], y=new double[rows.size()][classes];
        for(int i=0;i<rows.size();i++){
            String[] fields=rows.get(i).split(",");
            x[i]=new double[fields.length-1];
            for(int j=0;j<x[i].length;j++)x[i][j]=Double.parseDouble(fields[j]);
            y[i][Integer.parseInt(fields[fields.length-1])]=1;
        }
        int[] widths=args[2].isBlank()?new int[0]:Arrays.stream(args[2].split(",")).mapToInt(Integer::parseInt).toArray();
        var init=new CompositeInitializer(new XavierInitialization(),new ZeroInitializer());
        var model=new NeuralNetworkCore(x[0].length,widths,new Relu(),init,classes,new SoftMax(),init,new CrossEntropy());
        try(var writer=new RunWriter(Path.of(args[6]),"Kaggle run",model)){
            model.train(x,y,Integer.parseInt(args[3]),new Constant(),Double.parseDouble(args[5]),Integer.parseInt(args[4]),1,writer);
        }
    }
}

