//package junk.zzzzzzzzzzz.NNFileManager.MetaData.InputLayer;
//import junk.zzzzzzzzzzz.NNFileManager.MetaData.Section;
//
//import java.util.ArrayList;
//
//public class InputLayer {
//
//
//    private static final ArrayList<Section<?> >sectionTag = new ArrayList<>();
//
//    static {
//        sectionTag.add(new Section<Integer>("Size", Integer.class));
//    }
//
//    public static Integer parseInputLayer(String inputLayerData, String tag, int startIndex) {
//        int start=startIndex;
//        int end=0;
//        for(Section sections:sectionTag)
//        {
//            start=inputLayerData.indexOf(sections.name+":",start);
//            if(start==-1) throw new RuntimeException("missing"+sections.name);
//
//            end=inputLayerData.indexOf("\n",start+sections.name.length()+1);
//            if(end==-1) throw new RuntimeException("missing end of line for "+sections.name);
//
//
//            String raw=inputLayerData.substring(start + sections.name.length() + 1, end).trim();
//
//            sections.value=sections.convert(raw);
//
//            start=end;
//            System.out.println(sections.value);
//        }
//        int closeTagIndex = inputLayerData.indexOf(tag, start);
//        if (closeTagIndex == -1) {
//            throw new IllegalArgumentException("Missing closing tag for " + tag);
//        }
//
//        return closeTagIndex+tag.length();
//    }
//}
