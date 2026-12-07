package in.ravero.neuralcore.regression;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.activation.hidden.*;
import in.ravero.neuralcore.activation.output.*;
import in.ravero.neuralcore.initializer.*;
import in.ravero.neuralcore.initializer.bias.*;
import in.ravero.neuralcore.initializer.weight.WeightInitializer;
import in.ravero.neuralcore.initializer.weight.uniform.XavierInitialization;
import in.ravero.neuralcore.initializer.weight.normal.XavierNormalInitialization;
import in.ravero.neuralcore.layers.TrainableLayer;
import in.ravero.neuralcore.layers.output.OutputLayer;
import in.ravero.neuralcore.loss.*;
import in.ravero.neuralcore.learningrate.Constant;
import java.util.*;
import java.io.*;
import java.nio.file.*;

public class GradientRegressionTest {
 static PrintStream report=System.out;
 static int pass=0,fail=0;
 static void check(String name, boolean ok, String detail){if(ok)pass++;else fail++;report.printf("%s | %s | %s%n",ok?"PASS":"FAIL",name,detail);}
 static CompositeInitializer init(long seed){java.util.Random r=new java.util.Random(seed);return new CompositeInitializer((WeightInitializer)(a,b,c)->{double[][] w=new double[a][b];for(int i=0;i<a;i++)for(int j=0;j<b;j++)w[i][j]=r.nextDouble()*1.4-.7;return w;},(BiasInitializer)(n)->{double[] v=new double[n];for(int i=0;i<n;i++)v[i]=r.nextDouble()*.6-.3;return v;});}
 static NeuralNetworkCore model(int[] h,int out,HiddenActivationFunction a,OutputActivationFunction o,LossFunction l,long seed)throws Exception{return new NeuralNetworkCore(3,h,a,init(seed),out,o,init(seed+91),l);}
 static double loss(NeuralNetworkCore n,double[] x,double[] y){return n.lossFunction.loss(y,n.forward(x));}
 static List<TrainableLayer> layers(NeuralNetworkCore n){List<TrainableLayer> a=new ArrayList<>(n.hiddenLayers);a.add(n.outputLayer);return a;}
 static double gradError(NeuralNetworkCore n,double[] x,double[] y){n.forward(x);n.generateDelta(y);double max=0;int count=0;List<double[]> inputs=new ArrayList<>();inputs.add(x);for(var h:n.hiddenLayers)inputs.add(h.getOutput().clone());List<double[]> gradients=new ArrayList<>();for(var l:layers(n))gradients.add(l.getDelta().clone());int li=0;for(var l:layers(n)){double[] d=gradients.get(li), in=inputs.get(li++);for(int j=0;j<d.length;j++){double b=l.bias[j],eps=1e-5;l.bias[j]=b+eps;double hi=loss(n,x,y);l.bias[j]=b-eps;double lo=loss(n,x,y);l.bias[j]=b;max=Math.max(max,Math.abs((hi-lo)/(2*eps)-d[j]));count++;for(int i=0;i<l.weights.length;i++){double w=l.weights[i][j];l.weights[i][j]=w+eps;hi=loss(n,x,y);l.weights[i][j]=w-eps;lo=loss(n,x,y);l.weights[i][j]=w;max=Math.max(max,Math.abs((hi-lo)/(2*eps)-d[j]*in[i]));count++;}}}report.printf("  gradient parameters: %d, max abs error %.3g%n",count,max);return max;}
 static void gradientChecks()throws Exception{var hidden=new HiddenActivationFunction[]{new Relu(),new LeakyRelu(),new Sigmoid(),new Null()};var outputs=new OutputActivationFunction[]{new OSigmoid(),new OSigmoid(),new OSigmoid(),new ONull(),new SoftMax()};var losses=new LossFunction[]{new MeanSquareMethod(),new BCrossEntropy(),new CrossEntropy(),new MeanSquareMethod(),new CrossEntropy()};double[] x={.23,-.61,.85},y={.15,.6,.25};for(var h:hidden){for(int i=0;i<outputs.length;i++){var n=model(new int[]{5,4},3,h,outputs[i],losses[i],88);double er=gradError(n,x,y);check(h.getClass().getSimpleName()+" + "+outputs[i].getClass().getSimpleName()+" + "+losses[i].getClass().getSimpleName(),er<1e-7,"2 hidden layers; valid moderate inputs");}}var n=model(new int[]{},3,new Sigmoid(),new ONull(),new MeanSquareMethod(),9);double er=gradError(n,x,y);check("No hidden layer gradient",er<1e-7,"direct input to output");}
 static void training()throws Exception{double[][] x={{0,0,0},{0,1,0},{1,0,0},{1,1,0}},y={{0},{1},{1},{0}};var n=model(new int[]{6},1,new LeakyRelu(),new OSigmoid(),new MeanSquareMethod(),22);double before=0;for(int i=0;i<4;i++)before+=loss(n,x[i],y[i])/4;var hist=n.train(x,y,2500,new Constant(),.15);int correct=0;double after=0;StringJoiner predictions=new StringJoiner(", ");for(int i=0;i<4;i++){double p=n.forward(x[i])[0];predictions.add(String.format("%.4f",p));if(n.predict(x[i])==(int)y[i][0])correct++;after+=loss(n,x[i],y[i])/4;}check("XOR real training",correct==4&&after<before,String.format("loss %.6f -> %.6f, %d/4, p=[%s]",before,after,correct,predictions));}
 static void regression()throws Exception{var n=model(new int[]{3},3,new Null(),new ONull(),new MeanSquareMethod(),41);double[] x={.3,.5,-.8},y={.1,.2,.3};double[] before=n.forward(x),copy=before.clone();n.generateDelta(y);check("Linear derivative preserves prediction",Arrays.equals(before,copy),Arrays.toString(before));double beforeLoss=loss(n,x,y);n.backward(y,.01);double after=loss(n,x,y);check("Actual weight and bias update decreases loss",after<beforeLoss,beforeLoss+" -> "+after);}
 static void lossOrder()throws Exception{var n=model(new int[]{3},3,new Sigmoid(),new SoftMax(),new CrossEntropy(),17);double[] x={.2,.5,.7},y={0,1,0};double before=loss(n,x,y);double logged=n.train(new double[][]{x},new double[][]{y},1,new Constant(),0)[0];check("Cross entropy train argument order",Math.abs(before-logged)<1e-12,"expected "+before+" reported "+logged);}
    public static void main(String[] args) throws Exception {
        report = System.out;
        System.setOut(new PrintStream(OutputStream.nullOutputStream()));
        try {
            gradientChecks();
            regression();
            lossOrder();
            training();
            report.printf("REGRESSION PASS=%d FAIL=%d%n", pass, fail);
            if (fail != 0) throw new AssertionError("Regression failures");
        } finally {
            System.setOut(report);
        }
    }
}
