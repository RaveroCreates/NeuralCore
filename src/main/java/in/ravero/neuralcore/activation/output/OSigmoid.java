package in.ravero.neuralcore.activation.output;

public class OSigmoid implements OutputActivationFunction{
    @Override
    public double[] activate(double[] z) {
        double[] activated = new double[z.length];
        for(int i=0;i< z.length;i++)
        {
            activated[i]=new in.ravero.neuralcore.activation.hidden.Sigmoid().activate(z[i]);
        }
        return activated;
    }

    @Override
    public double[] derivative(double[] z,double[] activatedA) {
        double[] derivatives = new double[activatedA.length];
        for(int i=0;i<activatedA.length;i++){
            derivatives[i]=new in.ravero.neuralcore.activation.hidden.Sigmoid().derivative(z[i],activatedA[i]);
        }
        return derivatives;
    }
}
