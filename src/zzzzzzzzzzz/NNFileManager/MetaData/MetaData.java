//package junk.zzzzzzzzzzz.NNFileManager.MetaData;
//
//import junk.zzzzzzzzzzz.NNFileManager.Biases.Biases;
////import junk.zzzzzzzzzzz.NNFileManager.MetaData.HiddenLayer.HiddenLayer;
//import junk.zzzzzzzzzzz.NNFileManager.MetaData.InputLayer.InputLayer;
//import junk.zzzzzzzzzzz.NNFileManager.MetaData.LossFunction.LossFunction;
//import junk.zzzzzzzzzzz.NNFileManager.MetaData.OutputLayer.OutputLayer;
//import junk.zzzzzzzzzzz.NNFileManager.TriFunction;
//
//import java.util.ArrayList;
//
//public class MetaData {
//
//    static class Section {
//        String name;
//        TriFunction<String, String, Integer, Integer> parser;
//
//        Section(String name, TriFunction<String, String, Integer, Integer> parser) {
//            this.name = name;
//            this.parser = parser;
//        }
//    }
//
//    private static final ArrayList<Section> sectionTag = new ArrayList<>();
//
//    static {
////        sectionTag.add(new Section("InputLayer", InputLayer::parseInputLayer));
////        sectionTag.add(new Section("HiddenLayer", HiddenLayer::parseHiddenLayer));
//        sectionTag.add(new Section("OutputLayer", OutputLayer::parseOutputLayer));
//        sectionTag.add(new Section("LossFunction", LossFunction::parseLossFunction));
//    }
//
//    public static Integer parseMetaData(String data, String tag, int startIndex) {
//        int start = startIndex;
//        int end=0;
//        for(Section section : sectionTag) {
//            String startTag = "[" + section.name + "]";
//            String endTag= "[/" + section.name + "]";
//
//            start=data.indexOf(startTag, start);
//            if(start==-1) throw new RuntimeException("missing "+section.name);
//
//            end= section.parser.apply(data,endTag,start);
//            if(end==-1) throw new RuntimeException("error parsing "+section.name);
//            start=end;
//        }
//
//        return 0;
//    }
//}
