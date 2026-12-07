package in.ravero.neuralcore.layers.hidden;

public interface HiddenLayerInterface {
        /**
         * Performs the backward pass using the next layer’s weights and deltas.
         * Calculates this layer’s delta.
         * @param nextLayerWeights The weights of the next layer (shape: this.neurons x next.neurons).
         * @param nextLayerDelta The delta array from the next layer.
         */
        void calculateDelta(double[][] nextLayerWeights, double[] nextLayerDelta);

}
