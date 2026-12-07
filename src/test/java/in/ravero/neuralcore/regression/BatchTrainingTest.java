package in.ravero.neuralcore.regression;

import in.ravero.neuralcore.core.NeuralNetworkCore;
import in.ravero.neuralcore.activation.hidden.*;
import in.ravero.neuralcore.activation.output.*;
import in.ravero.neuralcore.initializer.CompositeInitializer;
import in.ravero.neuralcore.learningrate.Constant;
import in.ravero.neuralcore.exceptions.NeuralCoreException;
import in.ravero.neuralcore.exceptions.NeuralCoreException.Code;
import in.ravero.neuralcore.layers.TrainableLayer;
import in.ravero.neuralcore.layers.output.OutputLayer;
import in.ravero.neuralcore.loss.*;
import java.util.*;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

public class BatchTrainingTest {
    static int checks;
    static final double[][] X = {{.2,.7},{-.1,.9},{.6,.4},{.3,-.2},{.9,.8}};
    static final double[][] Y = {{1,0},{0,1},{0,1},{1,0},{0,1}};
    static void check(String name, boolean ok) {
        if (!ok) throw new AssertionError(name);
        checks++;
        System.out.println("PASS: " + name);
    }
    static NeuralNetworkCore network(HiddenActivationFunction activation, int[] sizes) throws Exception {
        CompositeInitializer init = LayerConfigurationTest.fixed(.07,.01);
        return new NeuralNetworkCore(2,sizes,activation,init,2,new SoftMax(),init,new CrossEntropy());
    }
    static NeuralNetworkCore network() throws Exception {
        return network(new Sigmoid(),new int[]{3,2});
    }
    static List<TrainableLayer> layers(NeuralNetworkCore n) {
        List<TrainableLayer> result = new ArrayList<>(n.hiddenLayers);
        result.add(n.outputLayer); return result;
    }
    static boolean same(NeuralNetworkCore a, NeuralNetworkCore b, double tolerance) {
        List<TrainableLayer> x=layers(a), y=layers(b);
        for(int l=0;l<x.size();l++) {
            TrainableLayer p=x.get(l),q=y.get(l);
            for(int i=0;i<p.bias.length;i++) if(Math.abs(p.bias[i]-q.bias[i])>tolerance)return false;
            for(int j=0;j<p.weights.length;j++) for(int i=0;i<p.bias.length;i++)
                if(Math.abs(p.weights[j][i]-q.weights[j][i])>tolerance)return false;
        }
        return true;
    }
    // Independent reference implementation uses legacy forward and delta APIs,
    // accumulates explicit gradients, then applies the mean once per batch.
    static double[] reference(NeuralNetworkCore n,int epochs,int batch,double lr) {
        List<TrainableLayer> ls=layers(n);
        double[] losses=new double[epochs];
        for(int e=0;e<epochs;e++) {
            for(int start=0;start<X.length;start+=batch) {
                int count=Math.min(batch,X.length-start);
                double[][][] dw=new double[ls.size()][][];
                double[][] db=new double[ls.size()][];
                for(int l=0;l<ls.size();l++) {
                    TrainableLayer p=ls.get(l);
                    dw[l]=new double[p.weights.length][p.bias.length]; db[l]=new double[p.bias.length];
                }
                for(int s=start;s<start+count;s++) {
                    double[] prediction=n.forward(X[s]);
                    losses[e]+=n.lossFunction.loss(Y[s],prediction);
                    n.generateDelta(Y[s]);
                    double[] input=X[s];
                    for(int l=0;l<ls.size();l++) {
                        TrainableLayer p=ls.get(l);double[] delta=p.getDelta();
                        for(int i=0;i<delta.length;i++){
                            db[l][i]+=delta[i];
                            for(int j=0;j<input.length;j++) dw[l][j][i]+=input[j]*delta[i];
                        }
                        input=p.getOutput();
                    }
                }
                for(int l=0;l<ls.size();l++) {
                    TrainableLayer p=ls.get(l);
                    for(int i=0;i<p.bias.length;i++) {
                        p.bias[i]-=lr*(db[l][i]/count);
                        for(int j=0;j<p.weights.length;j++) p.weights[j][i]-=lr*(dw[l][j][i]/count);
                    }
                }
            }
            losses[e]/=X.length;
        }
        return losses;
    }
    static boolean close(double[] a,double[] b) {
        if(a.length!=b.length)return false;
        for(int i=0;i<a.length;i++)if(Math.abs(a[i]-b[i])>1e-13)return false;
        return true;
    }
    static void failure(NeuralNetworkCore n,double[][] x,double[][] y,int batch,int workers,Code root) {
        try {n.train(x,y,1,new Constant(),.2,batch,workers);}
        catch(NeuralCoreException e) {check("Expected failure: "+root,e.getRootCode()==root);return;}
        throw new AssertionError("Training should fail");
    }
    public static void main(String[] args) throws Exception {
        NeuralNetworkCore old=network(), one=network();
        double[] oldLoss=old.train(X,Y,3,new Constant(),.2);
        double[] oneLoss=one.train(X,Y,3,new Constant(),.2,1,1);
        check("Batch size 1 preserves SGD parameters",same(old,one,1e-15));
        check("Batch size 1 preserves loss",close(oldLoss,oneLoss));
        NeuralNetworkCore seq=network(),par=network(),ref=network();
        double[] a=seq.train(X,Y,4,new Constant(),.2,3,1);
        double[] b=par.train(X,Y,4,new Constant(),.2,3,4);
        double[] c=reference(ref,4,3,.2);
        check("One worker and multiple workers give identical parameters",same(seq,par,0));
        check("One worker and multiple workers give identical losses",Arrays.equals(a,b));
        check("Independent mean-gradient reference including final short batch",same(ref,par,1e-15));
        check("Reference batch loss",close(b,c));
        NeuralNetworkCore full=network(new Sigmoid(),new int[]{}),fullRef=network(new Sigmoid(),new int[]{});
        full.train(X,Y,2,new Constant(),.2,100,2);
        reference(fullRef,2,100,.2);
        check("No hidden layers; batch size greater than dataset",same(full,fullRef,1e-15));
        NeuralNetworkCore bad=network(), untouched=network();
        failure(bad,new double[][]{X[0],new double[]{.1}},new double[][]{Y[0],Y[1]},2,2,Code.SHAPE);
        check("Failed worker leaves all weights and biases unchanged",same(bad,untouched,0));
        failure(bad,X,Y,0,2,Code.CONFIGURATION);
        failure(bad,X,Y,3,0,Code.CONFIGURATION);
        bad.forward(X[0]);
        bad.train(X,Y,1,new Constant(),.2,3,2);
        try {bad.generateDelta(Y[0]);throw new AssertionError("Stale forward state accepted");}
        catch(NeuralCoreException e){check("Batch training invalidates legacy forward state",e.getRootCode()==Code.STATE);}
        check("Last input recorded",bad.inputLayer.getNeuronsValue()==X[X.length-1]);
        CountDownLatch entered=new CountDownLatch(2);
        HiddenActivationFunction concurrent=new HiddenActivationFunction() {
            public double activate(double z) {
                entered.countDown();
                try {
                    if(!entered.await(3,TimeUnit.SECONDS))throw new IllegalStateException("Workers did not overlap");
                } catch(InterruptedException e){Thread.currentThread().interrupt();throw new RuntimeException(e);}
                return z;
            }
            public double derivative(double z,double a){return 1;}
        };
        NeuralNetworkCore overlap=network(concurrent,new int[]{1});
        overlap.train(new double[][]{X[0],X[1]},new double[][]{Y[0],Y[1]},1,new Constant(),.1,2,2);
        check("Two workers entered activation concurrently",entered.getCount()==0);
        CountDownLatch blocked=new CountDownLatch(2);
        HiddenActivationFunction interruptible=new HiddenActivationFunction() {
            public double activate(double z){
                blocked.countDown();
                try {Thread.sleep(10000);}
                catch(InterruptedException e){Thread.currentThread().interrupt();throw new RuntimeException(e);}
                return z;
            }
            public double derivative(double z,double a){return 1;}
        };
        NeuralNetworkCore stopped=network(interruptible,new int[]{1});
        NeuralNetworkCore baseline=network(new Sigmoid(),new int[]{1});
        Throwable[] failure=new Throwable[1]; boolean[] interrupted=new boolean[1];
        Thread trainer=new Thread(()->{
            try {stopped.train(new double[][]{X[0],X[1]},new double[][]{Y[0],Y[1]},1,new Constant(),.1,2,2);}
            catch(Throwable t){failure[0]=t;interrupted[0]=Thread.currentThread().isInterrupted();}
        });
        trainer.start();
        boolean ready=blocked.await(3,TimeUnit.SECONDS);
        trainer.interrupt();trainer.join(5000);
        check("Both workers started before interruption",ready);
        check("Interruption joins workers and preserves interrupt status",!trainer.isAlive()&&interrupted[0]
            &&failure[0] instanceof NeuralCoreException&&((NeuralCoreException)failure[0]).getRootCode()==Code.INTERRUPTED);
        check("Interrupted batch leaves parameters unchanged",same(stopped,baseline,0));
        check("No surviving batch worker threads",Thread.getAllStackTraces().keySet().stream().noneMatch(t->t.isAlive()&&t.getName().startsWith("NeuralCore-worker-")));
        // Record Thread identity, not name: recreating named threads cannot pass.
        Set<Thread> observed = ConcurrentHashMap.newKeySet();
        AtomicInteger calls = new AtomicInteger();
        HiddenActivationFunction recording = new HiddenActivationFunction() {
            public double activate(double z) {
                observed.add(Thread.currentThread());
                calls.incrementAndGet();
                return z;
            }
            public double derivative(double z,double a){return 1;}
        };
        NeuralNetworkCore reused = network(recording, new int[]{1});
        NeuralNetworkCore reuseReference = network(new in.ravero.neuralcore.activation.hidden.Null(), new int[]{1});
        boolean[] barrier = {true};
        int[] updates = {0};
        // Make gradient descent deliberately slow enough to detect premature work.
        reused.outputLayer = new OutputLayer(1, 2, 2, LayerConfigurationTest.fixed(.07,.01), new SoftMax()) {
            @Override
            public void updateLayer(double[][] inputs, double[][] deltas, double rate) {
                int expected = (updates[0] / 2) * X.length + (updates[0] % 2 == 0 ? 3 : 5);
                barrier[0] &= calls.get() == expected && observed.stream().allMatch(Thread::isAlive);
                super.updateLayer(inputs, deltas, rate);
                try {Thread.sleep(5);}
                catch(InterruptedException e){Thread.currentThread().interrupt();throw new RuntimeException(e);}
                barrier[0] &= calls.get() == expected;
                updates[0]++;
            }
        };
        double[] reusedLoss = reused.train(X,Y,6,new Constant(),.2,3,3);
        double[] expectedLoss = reference(reuseReference,6,3,.2);
        check("Exactly three thread identities across twelve batches", observed.size()==3);
        check("Workers remain alive but do not compute during gradient descent", barrier[0]&&updates[0]==12);
        check("Every sample computed exactly once per epoch",calls.get()==6*X.length);
        check("Reused workers read updated parameters, including short batches",
                same(reused,reuseReference,1e-15)&&close(reusedLoss,expectedLoss));
        check("All reusable workers terminate after normal training",
                observed.stream().noneMatch(Thread::isAlive));
        NeuralNetworkCore laterFailure=network(),firstBatchOnly=network();
        double[][] malformed={X[0],X[1],new double[]{.1},X[3]};
        double[][] labels={Y[0],Y[1],Y[2],Y[3]};
        firstBatchOnly.train(new double[][]{X[0],X[1]},new double[][]{Y[0],Y[1]},1,new Constant(),.2,2,1);
        failure(laterFailure,malformed,labels,2,2,Code.SHAPE);
        check("A failed later batch preserves exactly the previous successful update",
                same(laterFailure,firstBatchOnly,0));
        NeuralNetworkCore scheduleFailure=network();
        try {
            scheduleFailure.train(X,Y,2,(epoch,rate)->{
                if(epoch==1)throw new IllegalStateException("schedule failure");
                return rate;
            },.2,2,2);
            throw new AssertionError("Expected schedule failure");
        } catch(NeuralCoreException e) {
            check("Schedule failure propagates while workers are idle",e.getCause() instanceof IllegalStateException);
        }
        check("No workers remain after training failures",
                Thread.getAllStackTraces().keySet().stream().noneMatch(t->t.isAlive()&&t.getName().startsWith("NeuralCore-worker-")));
        System.out.println("ALL "+checks+" BATCH TRAINING CHECKS PASSED");
    }
}
