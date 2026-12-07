//package junk.zzzzzzzzzzz.NNFileManager.MetaData;
//
//import NeuralNetwork.ActivationFunctions.output.OutputActivationFunction;
//import NeuralNetwork.NeuralNetworkCore;
//import NeuralNetwork.ActivationFunctions.hidden.HiddenActivationFunction;
//
//import java.util.HashMap;
//
//
//public class Section<T> {
//    public String name;
//
//    public T value;
//    Class<T> type;
//
//    static HashMap<String,Class<? extends HiddenActivationFunction>> hiddenActivationFunctionHashMap= new HashMap<>();
//    static HashMap<String,Class<? extends OutputActivationFunction>> outputActivationFunctionHashMap= new HashMap<>();
//
//    static{
//        hiddenActivationFunctionHashMap.put("Sigmoid",NeuralNetwork.ActivationFunctions.hidden.Sigmoid.class);
//        hiddenActivationFunctionHashMap.put("Relu", NeuralNetwork.ActivationFunctions.hidden.Relu.class);
//        hiddenActivationFunctionHashMap.put("Null", NeuralNetwork.ActivationFunctions.hidden.Null.class);
//
//        outputActivationFunctionHashMap.put("Softmax", NeuralNetwork.ActivationFunctions.output.SoftMax.class);
//        outputActivationFunctionHashMap.put("OSigmoid", NeuralNetwork.ActivationFunctions.output.OSigmoid.class);
//        outputActivationFunctionHashMap.put("ONull", NeuralNetwork.ActivationFunctions.output.ONull.class);
//
//
//    }
//
//
//
//    public Section(String name, Class<T> type) {
//        this.name = name;
//        this.type = type;
//    }
//
//    public T convert(String str) {
//        if (type == Integer.class)
//            return type.cast(Integer.parseInt(str));
//        else if (type == Double.class)
//            return type.cast(Double.parseDouble(str));
//        else if (type == Boolean.class)
//            return type.cast(Boolean.parseBoolean(str));
//        else if (type == String.class)
//            return type.cast(str);
//        else if (type== Integer[].class) {
//            str=str.replace("[", "").replace("]", "").trim();
//
//            String[] parts = str.split(",");
//            Integer[] array = new Integer[parts.length];
//            for (int i = 0; i < parts.length; i++) {
//                array[i] = Integer.parseInt(parts[i].trim());
//            }
//            return type.cast(array);
//        }
//        else if(type== HiddenActivationFunction.class){
//            return hiddenActivationFunctionHashMap.get(str).getDeclaredConstructor().newInstance();
//        }
//        else if(type== OutputActivationFunction.class){
//            return type.cast(outputActivationFunctionHashMap.get(str));
//        }
//        else  throw new RuntimeException("Unsupported type " + type.getName());
//    }
//}