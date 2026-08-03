package NeuralNetwork.lossfunction;

public class CrossEntropy implements LossFunction{
    @Override
    public double loss(double[] expected, double[] derived) {
        double ans=0;
        for (int i = 0; i < expected.length; i++) {
            ans+= expected[i]*Math.log(derived[i]+1e-15);
        }
        return -ans;
    }

    @Override
    public double[] derivative(double[] expected, double[] derived) {
        double[] derivative = new double[expected.length];
        for (int i = 0; i < expected.length; i++) {
            derivative[i]=-expected[i]/(derived[i]+ 1e-15);

        }
        return derivative;
    }
}
