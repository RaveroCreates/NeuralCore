package in.ravero.neuralcore.persistence;

import in.ravero.neuralcore.core.NeuralNetworkCore;

import java.io.*;

public class SaveNeuralNetwork {
    public static boolean  save(NeuralNetworkCore nn, String filePath)  {
        try {
            FileOutputStream fos= new FileOutputStream(filePath);
            ObjectOutputStream obj= new ObjectOutputStream(fos);
            obj.writeObject(nn);
            obj.close();
            fos.close();
        } catch (FileNotFoundException e) {
            System.out.println(e);
            return false;
        }
        catch (IOException f)
        {
            System.out.println(f);
            return false;
        }
        return true;
    }
    public static NeuralNetworkCore load(String filePath)  {
        NeuralNetworkCore nn;
        try{
            FileInputStream fis= new FileInputStream(filePath);
            ObjectInputStream ois= new ObjectInputStream(fis);
            nn= (NeuralNetworkCore) ois.readObject();
            ois.close();
            fis.close();
        }
        catch (FileNotFoundException e){
            System.out.println(e);
            return null;
        }
        catch (IOException f)
        {
            System.out.println(f);
            return null;
        }
        catch (ClassNotFoundException c)
        {
            System.out.println(c);
            return null;
        }
        return nn;
    }
}
