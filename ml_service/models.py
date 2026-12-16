"""
ISHARA TensorFlow/Keras Sequence Architectures for 176-Dimensional Multimodal ISL Recognition.
Supports:
  1. BiLSTM + GRU + CTC
  2. Temporal Transformer + CTC
  3. Conformer + CTC
  4. Multimodal Sequence-to-Sequence Transformer (Gloss / English / Kannada)
"""

from typing import Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

FEATURE_DIM = 176


def build_bilstm_gru_ctc(num_classes: int, hidden_units: int = 192) -> keras.Model:
    inputs = keras.Input(shape=(None, FEATURE_DIM), name="landmarks_176")
    x = layers.Masking(mask_value=0.0)(inputs)
    x = layers.LayerNormalization()(x)
    x = layers.Dense(256, activation="gelu")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(hidden_units, return_sequences=True))(x)
    x = layers.Bidirectional(layers.GRU(hidden_units // 2, return_sequences=True))(x)
    x = layers.Dense(128, activation="gelu")(x)
    # +1 class reserved for CTC blank token
    logits = layers.Dense(num_classes + 1, name="ctc_logits")(x)
    return keras.Model(inputs=inputs, outputs=logits, name="ishara_bilstm_gru_ctc")


def _transformer_block(x: tf.Tensor, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.15) -> tf.Tensor:
    attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
    ff = layers.Dense(ff_dim, activation="gelu")(x)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(embed_dim)(ff)
    return layers.LayerNormalization(epsilon=1e-6)(x + ff)


def build_temporal_transformer_ctc(num_classes: int, embed_dim: int = 192, num_layers: int = 4) -> keras.Model:
    inputs = keras.Input(shape=(None, FEATURE_DIM), name="landmarks_176")
    x = layers.Dense(embed_dim)(inputs)
    x = layers.LayerNormalization()(x)
    for _ in range(num_layers):
        x = _transformer_block(x, embed_dim=embed_dim, num_heads=6, ff_dim=embed_dim * 2)
    logits = layers.Dense(num_classes + 1, name="ctc_logits")(x)
    return keras.Model(inputs=inputs, outputs=logits, name="ishara_temporal_transformer_ctc")


def build_conformer_ctc(num_classes: int, embed_dim: int = 192, num_blocks: int = 4) -> keras.Model:
    inputs = keras.Input(shape=(None, FEATURE_DIM), name="landmarks_176")
    x = layers.Dense(embed_dim)(inputs)
    for _ in range(num_blocks):
        # Feed-forward half step
        ff1 = layers.Dense(embed_dim * 2, activation="swish")(layers.LayerNormalization()(x))
        ff1 = layers.Dense(embed_dim)(ff1)
        x = x + 0.5 * ff1
        # Multi-head self attention
        attn = layers.MultiHeadAttention(num_heads=6, key_dim=embed_dim // 6)(x, x)
        x = layers.LayerNormalization()(x + attn)
        # Depthwise temporal convolution module
        conv = layers.DepthwiseConv1D(kernel_size=7, padding="same")(x)
        conv = layers.BatchNormalization()(conv)
        conv = layers.Activation("swish")(conv)
        conv = layers.Dense(embed_dim)(conv)
        x = layers.LayerNormalization()(x + conv)
        # Feed-forward half step
        ff2 = layers.Dense(embed_dim * 2, activation="swish")(layers.LayerNormalization()(x))
        ff2 = layers.Dense(embed_dim)(ff2)
        x = layers.LayerNormalization()(x + 0.5 * ff2)
    logits = layers.Dense(num_classes + 1, name="ctc_logits")(x)
    return keras.Model(inputs=inputs, outputs=logits, name="ishara_conformer_ctc")


def build_multimodal_seq2seq_transformer(
    vocab_size: int, embed_dim: int = 256, num_enc_layers: int = 4, num_dec_layers: int = 3
) -> keras.Model:
    enc_inputs = keras.Input(shape=(None, FEATURE_DIM), name="landmarks_176")
    dec_inputs = keras.Input(shape=(None,), dtype="int32", name="target_tokens")

    enc = layers.Dense(embed_dim)(enc_inputs)
    for _ in range(num_enc_layers):
        enc = _transformer_block(enc, embed_dim=embed_dim, num_heads=8, ff_dim=embed_dim * 2)

    dec = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)(dec_inputs)
    for _ in range(num_dec_layers):
        self_attn = layers.MultiHeadAttention(num_heads=8, key_dim=embed_dim // 8)(dec, dec, use_causal_mask=True)
        dec = layers.LayerNormalization()(dec + self_attn)
        cross_attn = layers.MultiHeadAttention(num_heads=8, key_dim=embed_dim // 8)(dec, enc)
        dec = layers.LayerNormalization()(dec + cross_attn)
        ff = layers.Dense(embed_dim * 2, activation="gelu")(dec)
        ff = layers.Dense(embed_dim)(ff)
        dec = layers.LayerNormalization()(dec + ff)

    logits = layers.Dense(vocab_size, name="seq2seq_logits")(dec)
    return keras.Model(inputs=[enc_inputs, dec_inputs], outputs=logits, name="ishara_multimodal_seq2seq")


def build_bilstm_gru_sequence_classifier(num_classes: int, hidden_units: int = 192) -> keras.Model:
    """Temporal sequence classifier for segmented dynamic ISL gestures (COME, GO, THANK_YOU, etc.)."""
    inputs = keras.Input(shape=(None, FEATURE_DIM), name="landmarks_176")
    x = layers.Masking(mask_value=0.0)(inputs)
    x = layers.LayerNormalization()(x)
    x = layers.Dense(256, activation="gelu")(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Bidirectional(layers.LSTM(hidden_units, return_sequences=True))(x)
    x = layers.Bidirectional(layers.GRU(hidden_units // 2, return_sequences=False))(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.25)(x)
    probs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(x)
    return keras.Model(inputs=inputs, outputs=probs, name="ishara_bilstm_gru_seq_classifier")


def build_temporal_transformer_sequence_classifier(
    num_classes: int, embed_dim: int = 192, num_layers: int = 3
) -> keras.Model:
    """Transformer temporal encoder + global pooling classifier for dynamic ISL gestures."""
    inputs = keras.Input(shape=(None, FEATURE_DIM), name="landmarks_176")
    x = layers.Dense(embed_dim)(inputs)
    x = layers.LayerNormalization()(x)
    for _ in range(num_layers):
        x = _transformer_block(x, embed_dim=embed_dim, num_heads=6, ff_dim=embed_dim * 2)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.2)(x)
    probs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(x)
    return keras.Model(inputs=inputs, outputs=probs, name="ishara_transformer_seq_classifier")

