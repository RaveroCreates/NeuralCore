//package junk.zzzzzzzzzzz.NNFileManager;
//
//import junk.zzzzzzzzzzz.NNFileManager.Biases.Biases;
//import junk.zzzzzzzzzzz.NNFileManager.MetaData.MetaData;
//import junk.zzzzzzzzzzz.NNFileManager.Weights.Weights;
//import NeuralNetwork.NeuralNetworkCore;
//
//import java.io.*;
//import java.util.ArrayList;
//
//
//public class junk.zzzzzzzzzzz.NNFileManager {
//
//    static class Section {
//        String name;
//        TriFunction<String, String,Integer, Integer> parser;
//
//        Section(String name, TriFunction<String,String,Integer, Integer> parser) {
//            this.name = name;
//            this.parser = parser;
//        }
//    }
//
//    private final ArrayList<Section> sectionTag = new ArrayList<>();
//
//    public junk.zzzzzzzzzzz.NNFileManager() {
//        sectionTag.add(new Section("MetaData", MetaData::parseMetaData));
//        sectionTag.add(new Section("Weights", Weights::parseWeights));
//        sectionTag.add(new Section("Biases", Biases::parseBiases));
//    }
//
//    public void saveNetwork(NeuralNetworkCore nn, String filePath, String password) {
//        try{
//          BufferedWriter writer = new BufferedWriter(new FileWriter(filePath));
//            String content = content(nn);
//            String encryptedContent = encryptContent(content, password);
//            writer.write(encryptedContent);
//            writer.close();
//        } catch (IOException e) {
//            throw new RuntimeException(e);
//        }
//    }
//
//    public NeuralNetworkCore loadNetwork(String filePath, String password) {
//        NeuralNetworkCore nn=null;
//        try{
//            BufferedReader reader = new BufferedReader(new FileReader(filePath));
//            String encryptedContent= getContent(reader);
//            String decryptedContent = decryptContent(encryptedContent, password);
//            return Build(decryptedContent);
//        } catch (Exception e) {
//            throw new RuntimeException(e);
//        }
//    }
//    private String content(NeuralNetworkCore nn)
//    {
//
//        return "[NeuralNetwork]\n" +
//                "[MetaData]\n" +
//                nn + "\n" +
//                "[/MetaData]\n" +
//
//                "[Weights]\n" +
//                nn.hiddenLayerWeights() + "\n" +
//                nn.outputLayerWeights() + "\n" +
//                "[/Weights]\n" +
//
//                "[Biases]\n" +
//                nn.hiddenLayerBiases() + "\n" +
//                nn.outputLayerBiases() + "\n" +
//                "[/Biases]\n" +
//                "[/NeuralNetwork]";
//    }
//    private String getContent(BufferedReader reader) throws IOException {
//        StringBuilder encryptedContent= new StringBuilder();
//        String line=reader.readLine();
//        while(line!=null)
//        {
//            encryptedContent.append(line).append("\n");
//            line=reader.readLine();
//        }
//        reader.close();
//        return encryptedContent.toString();
//    }
//
//    private String encryptContent(String content, String password)
//    {
//        if(password.isEmpty()) {
//            return content;
//        }
//
//        StringBuilder encrypted = new StringBuilder();
//        int index=0;
//
//        for(int i=0;i<content.length();i++)
//        {
//            index=index%password.length();
//            char c = content.charAt(i);
//            char p = password.charAt(index++);
//            char encryptedChar = (char)(c + p);
//            encrypted.append(encryptedChar);
//        }
//
//        return encrypted.toString();
//    }
//
//    private String decryptContent(String encryptedContent, String password)
//    {
//        if(password.isEmpty()) {
//            return encryptedContent;
//        }
//
//        StringBuilder decrypted = new StringBuilder();
//        int index=0;
//
//        for(int i=0;i<encryptedContent.length();i++)
//        {
//            index=index%password.length();
//            char c = encryptedContent.charAt(i);
//            char p = password.charAt(index++);
//            char decryptedChar = (char)(c - p);
//            decrypted.append(decryptedChar);
//        }
//
//        return decrypted.toString();
//    }
//
//
//    private NeuralNetworkCore Build(String data) {
//        int start;
//        int end = 0;
//
//        for (Section temp : sectionTag) {
//            String tag = "[" + temp.name+ "]";
//            String endTag ="[/" +temp.name+ "]";
//
//            start = data.indexOf(tag, end);
//            end=temp.parser.apply(data,endTag,start);
//            start=end;
//        }
//
//        return null;
//    }
//
//}
