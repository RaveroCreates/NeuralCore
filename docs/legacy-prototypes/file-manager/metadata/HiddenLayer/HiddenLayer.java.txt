//package junk.zzzzzzzzzzz.NNFileManager.MetaData.HiddenLayer;
//
//import junk.zzzzzzzzzzz.NNFileManager.MetaData.Section;
//import NeuralNetwork.Initializer.CompositeInitializer;
//import NeuralNetwork.ActivationFunctions.hidden.HiddenActivationFunction;
//
//import java.util.ArrayList;
//
//public class HiddenLayer {
//
//
//
//    private static final ArrayList<Section<?>> sectionTag = new ArrayList<>();
//
//    static {
//        sectionTag.add(new Section<Integer>("Count", Integer.class));
//        sectionTag.add(new Section<Integer[]>("Sizes",Integer[].class));
//        sectionTag.add(new Section<HiddenActivationFunction>("ActivationFunction", HiddenActivationFunction.class));
//        sectionTag.add(new Section<CompositeInitializer[]>("Initializer", CompositeInitializer[].class));
//    }
//
//    public static Integer parseHiddenLayer(String hiddenLayerData, String tag, int startIndex) {
//        int start = startIndex;
//        int end=0;
//
//        for (Section section : sectionTag) {
//            start = hiddenLayerData.indexOf(section.name + ":", start);
//            if (start == -1) throw new RuntimeException("missing"+section.name);
//
//            end = hiddenLayerData.indexOf(",\n", start);
//            if (end == -1) throw new RuntimeException("missing end of line for " + section.name);
//
//            String raw= hiddenLayerData.substring(start + section.name.length() + 1, end).trim();
//            section.value = section.convert(raw);
//
//            System.out.println(section.value.getClass());
//
//            start = end;
//        }
//
//        // Find closing tag
//        int closeTagIndex = hiddenLayerData.indexOf(tag, start);
//        if (closeTagIndex == -1)
//            throw new IllegalArgumentException("Missing closing tag for " + tag);
//
//        return closeTagIndex +tag.length();
//    }
//}
