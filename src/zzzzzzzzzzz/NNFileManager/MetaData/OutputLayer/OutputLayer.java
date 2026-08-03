package zzzzzzzzzzz.NNFileManager.MetaData.OutputLayer;

import java.util.ArrayList;

public class OutputLayer {

    static class Section {
        String name;
        String value;

        Section(String name) {
            this.name = name;
        }
    }

    private static final ArrayList<Section> sectionTag = new ArrayList<>();

    static {
        sectionTag.add(new Section("Size"));
        sectionTag.add(new Section("ActivationFunction"));
        sectionTag.add(new Section("Initializer"));
    }

    public static Integer parseOutputLayer(String outputLayerData, String tag, int startIndex) {
        int start = startIndex;
        int end=0;

        for (Section section : sectionTag) {
            start = outputLayerData.indexOf(section.name + ":", start);
            if (start == -1) throw new RuntimeException("missing"+section.name);

            end = outputLayerData.indexOf(",\n", start);
            if (end == -1) throw new RuntimeException("missing end of line for " + section.name);

            section.value = outputLayerData.substring(start + section.name.length() + 1, end).trim();
            System.out.println(section.value);
            start = end;
        }

        // Find closing tag
        int closeTagIndex = outputLayerData.indexOf(tag, start);
        if (closeTagIndex == -1)
            throw new IllegalArgumentException("Missing closing tag for " + tag);

        return closeTagIndex +tag.length();
    }

    private static String getValue(String key) {
        for (Section s : sectionTag) {
            if (s.name.equals(key)) return s.value;
        }
        return null;
    }
}
