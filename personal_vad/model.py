"""Personal VAD 1.0 and 2.0 neural network models.

Implements:
- Personal VAD 1.0 (arXiv:1908.04284): 2-layer unidirectional LSTM (64 units) +
  64-unit ReLU FC + 3-class linear output, supporting `ET`, `ST`, `SET`, and
  `SC` conditioning modes.
- Personal VAD 2.0 (arXiv:2204.03793):
  - 4-layer causal streaming Conformer (`model_dim=64`, `num_heads=8`,
    `left_context=31`, `right_context=0`, `kernel_size=7`, `ffn_multiplier=8`).
  - 3-layer Layer-Normalized LSTM (`256` units) with 256-unit ReLU input
    projection.
  - Speaker conditioning via input concatenation (`CONCAT`), Feature-wise Linear
    Modulation on target speaker d-vector (`FILM_DVECTOR`, E1), Speaker Pre-Net
    cosine similarity FiLM (`FILM_COS`, E2), Speaker Pre-Net cosine similarity
    concatenation (`CONCAT_COS`), and combined d-vector + cosine similarity FiLM
    (`FILM_DVECTOR_COS`, E3).
"""

from collections.abc import Mapping
from typing import Any, Optional, Union
import tensorflow as tf
from . import configs
from . import layers


class PersonalVadModel(tf.keras.Model):
  """Unified Keras model for Personal VAD 1.0 and Personal VAD 2.0."""

  def __init__(
      self,
      config: Optional[configs.ModelConfig] = None,
      name: str = "personal_vad_model",
  ):
    super().__init__(name=name)
    self.config = config or configs.ModelConfig.pvad_v1()
    self.input_proj: Optional[tf.keras.layers.Layer] = None
    self.post_fc: Optional[tf.keras.layers.Layer] = None
    self.speaker_prenet: Optional[layers.SpeakerPreNet] = None
    self.film_layer: Optional[layers.FeatureWiseModulationLayer] = None
    self.lstm_layers: list[tf.keras.layers.LSTM] = []
    self.lstm_norms: list[Optional[tf.keras.layers.LayerNormalization]] = []
    self.conformer_blocks: list[layers.ConformerBlock] = []
    self._build_submodules()

  def _uses_input_concat(self) -> bool:
    return self.config.conditioning_mode in (
        configs.ConditioningMode.ET,
        configs.ConditioningMode.ST,
        configs.ConditioningMode.SET,
        configs.ConditioningMode.CONCAT,
    )

  def _uses_prenet(self) -> bool:
    return self.config.conditioning_mode in (
        configs.ConditioningMode.FILM_COS,
        configs.ConditioningMode.CONCAT_COS,
        configs.ConditioningMode.FILM_DVECTOR_COS,
    )

  def _uses_film(self) -> bool:
    return self.config.conditioning_mode in (
        configs.ConditioningMode.FILM_DVECTOR,
        configs.ConditioningMode.FILM_COS,
        configs.ConditioningMode.FILM_DVECTOR_COS,
    )

  def _build_submodules(self) -> None:
    """Instantiates backbone, speaker Pre-Net, FiLM, and classifier layers."""
    cfg = self.config

    if cfg.backbone == configs.BackboneType.LSTM_V1:
      self.input_proj = None
      self.lstm_layers = [
          tf.keras.layers.LSTM(
              cfg.lstm_units,
              return_sequences=True,
              return_state=True,
              name=f"lstm_{i}",
          )
          for i in range(cfg.lstm_num_layers)
      ]
      self.lstm_norms = []
      self.post_fc = tf.keras.layers.Dense(
          cfg.fc_units, activation="relu", name="post_fc"
      )
      backbone_out_dim = cfg.fc_units

    elif cfg.backbone == configs.BackboneType.LSTM_V2:
      self.input_proj = tf.keras.layers.Dense(
          cfg.fc_units, activation="relu", name="input_fc"
      )
      self.lstm_layers = [
          tf.keras.layers.LSTM(
              cfg.lstm_units,
              return_sequences=True,
              return_state=True,
              name=f"lstm_{i}",
          )
          for i in range(cfg.lstm_num_layers)
      ]
      self.lstm_norms = [
          tf.keras.layers.LayerNormalization(
              epsilon=1e-6, name=f"lstm_ln_{i}"
          )
          if cfg.use_layer_norm
          else None
          for i in range(cfg.lstm_num_layers)
      ]
      self.post_fc = None
      backbone_out_dim = cfg.lstm_units

    elif cfg.backbone == configs.BackboneType.CONFORMER:
      self.input_proj = tf.keras.layers.Dense(
          cfg.conformer_dim, name="conformer_input_proj"
      )
      self.conformer_blocks = [
          layers.ConformerBlock(
              model_dim=cfg.conformer_dim,
              num_heads=cfg.conformer_num_heads,
              left_context=cfg.conformer_left_context,
              right_context=cfg.conformer_right_context,
              kernel_size=cfg.conformer_kernel_size,
              ffn_multiplier=cfg.conformer_ffn_multiplier,
              dropout_rate=cfg.dropout_rate,
              name=f"conformer_block_{i}",
          )
          for i in range(cfg.conformer_num_layers)
      ]
      self.post_fc = None
      backbone_out_dim = cfg.conformer_dim
    else:
      raise ValueError(f"Unsupported backbone: {cfg.backbone}")

    if self._uses_prenet():
      self.speaker_prenet = layers.SpeakerPreNet(
          num_layers=cfg.prenet_num_layers,
          model_dim=cfg.prenet_dim,
          output_dim=cfg.prenet_output_dim,
          num_heads=cfg.conformer_num_heads,
          left_context=cfg.conformer_left_context,
          right_context=cfg.conformer_right_context,
          kernel_size=cfg.conformer_kernel_size,
          ffn_multiplier=cfg.conformer_ffn_multiplier,
          dropout_rate=cfg.dropout_rate,
          name="speaker_prenet",
      )
    else:
      self.speaker_prenet = None

    if self._uses_film():
      self.film_layer = layers.FeatureWiseModulationLayer(
          feature_dim=backbone_out_dim,
          has_bias=cfg.film_has_bias,
          apply_residual=cfg.film_apply_residual,
          name="film_layer",
      )
    else:
      self.film_layer = None

    self.classifier = tf.keras.layers.Dense(
        cfg.num_classes, name="classifier"
    )

  def _unpack_inputs(
      self,
      inputs: Union[
          Mapping[str, tf.Tensor],
          tuple[tf.Tensor, ...],
          list[tf.Tensor],
          tf.Tensor,
      ],
      speaker_embedding: Optional[tf.Tensor] = None,
      cosine_score: Optional[tf.Tensor] = None,
  ) -> tuple[tf.Tensor, Optional[tf.Tensor], Optional[tf.Tensor]]:
    """Normalizes model inputs into `(features, spk_emb, cos_score)`."""
    if isinstance(inputs, Mapping):
      features = tf.convert_to_tensor(inputs["features"], dtype=tf.float32)
      spk_emb = inputs.get("speaker_embedding", speaker_embedding)
      if spk_emb is not None:
        spk_emb = tf.convert_to_tensor(spk_emb, dtype=tf.float32)
      cos_score = inputs.get("cosine_score", cosine_score)
      if cos_score is not None:
        cos_score = tf.convert_to_tensor(cos_score, dtype=tf.float32)
      return features, spk_emb, cos_score

    if isinstance(inputs, (tuple, list)):
      features = tf.convert_to_tensor(inputs[0], dtype=tf.float32)
      spk_emb = (
          tf.convert_to_tensor(inputs[1], dtype=tf.float32)
          if len(inputs) > 1 and inputs[1] is not None
          else speaker_embedding
      )
      cos_score = (
          tf.convert_to_tensor(inputs[2], dtype=tf.float32)
          if len(inputs) > 2 and inputs[2] is not None
          else cosine_score
      )
      return features, spk_emb, cos_score

    features = tf.convert_to_tensor(inputs, dtype=tf.float32)
    if speaker_embedding is not None:
      speaker_embedding = tf.convert_to_tensor(
          speaker_embedding, dtype=tf.float32
      )
    if cosine_score is not None:
      cosine_score = tf.convert_to_tensor(cosine_score, dtype=tf.float32)
    return features, speaker_embedding, cosine_score

  def _prepare_backbone_input(
      self,
      features: tf.Tensor,
      speaker_embedding: Optional[tf.Tensor],
      cosine_score: Optional[tf.Tensor],
  ) -> tf.Tensor:
    """Constructs the input tensor to the backbone network."""
    mode = self.config.conditioning_mode
    seq_len = tf.shape(features)[1]

    if mode == configs.ConditioningMode.SC or not self._uses_input_concat():
      return features

    parts = [features]
    if mode in (
        configs.ConditioningMode.ET,
        configs.ConditioningMode.SET,
        configs.ConditioningMode.CONCAT,
    ):
      if speaker_embedding is None:
        raise ValueError(
            f"speaker_embedding is required for conditioning mode {mode.value}"
        )
      norm_emb = layers.safe_l2_normalize(speaker_embedding, axis=-1)
      if norm_emb.shape.rank == 2:
        tiled_emb = tf.tile(tf.expand_dims(norm_emb, axis=1), [1, seq_len, 1])
      else:
        tiled_emb = norm_emb
      parts.append(tiled_emb)

    if mode in (configs.ConditioningMode.ST, configs.ConditioningMode.SET):
      if cosine_score is None:
        raise ValueError(
            f"cosine_score is required for conditioning mode {mode.value}"
        )
      if cosine_score.shape.rank == 2:
        cosine_score = tf.expand_dims(cosine_score, axis=-1)
      parts.append(cosine_score)

    return tf.concat(parts, axis=-1)

  def _apply_post_backbone_conditioning(
      self,
      hidden: tf.Tensor,
      raw_features: tf.Tensor,
      speaker_embedding: Optional[tf.Tensor],
      training: bool = False,
  ) -> tf.Tensor:
    """Applies Speaker Pre-Net and/or FiLM modulation after the backbone."""
    mode = self.config.conditioning_mode
    if mode in (
        configs.ConditioningMode.SC,
        configs.ConditioningMode.ST,
        configs.ConditioningMode.ET,
        configs.ConditioningMode.SET,
        configs.ConditioningMode.CONCAT,
    ):
      return hidden

    if speaker_embedding is None:
      raise ValueError(
          f"speaker_embedding is required for conditioning mode {mode.value}"
      )
    norm_emb = layers.safe_l2_normalize(speaker_embedding, axis=-1)

    if mode == configs.ConditioningMode.FILM_DVECTOR:
      assert self.film_layer is not None
      return self.film_layer(hidden, norm_emb)

    # Modes using SpeakerPreNet: FILM_COS, CONCAT_COS, FILM_DVECTOR_COS
    assert self.speaker_prenet is not None
    cos_sim = self.speaker_prenet(
        raw_features, norm_emb, training=training
    )
    assert isinstance(cos_sim, tf.Tensor)
    if mode == configs.ConditioningMode.FILM_COS:
      assert self.film_layer is not None
      return self.film_layer(hidden, cos_sim)
    if mode == configs.ConditioningMode.CONCAT_COS:
      return tf.concat([hidden, cos_sim], axis=-1)
    if mode == configs.ConditioningMode.FILM_DVECTOR_COS:
      assert self.film_layer is not None
      seq_len = tf.shape(hidden)[1]
      if norm_emb.shape.rank == 2:
        tiled_emb = tf.tile(tf.expand_dims(norm_emb, axis=1), [1, seq_len, 1])
      else:
        tiled_emb = norm_emb
      modulator = tf.concat([tiled_emb, cos_sim], axis=-1)
      return self.film_layer(hidden, modulator)

    raise ValueError(f"Unhandled conditioning mode: {mode}")

  def call(
      self,
      inputs: Any,
      training: bool = False,
      mask: Any = None,
      speaker_embedding: Optional[tf.Tensor] = None,
      cosine_score: Optional[tf.Tensor] = None,
  ) -> tf.Tensor:
    """Computes frame-level Personal VAD logits `[batch, time, num_classes]`.

    Args:
      inputs: Either a dictionary with keys `"features"`, `"speaker_embedding"`,
        and optional `"cosine_score"`, a tuple `(features, speaker_embedding[,
        cosine_score])`, or the `features` tensor `[batch, time, feature_dim]`.
      training: Boolean indicating whether the call is in training mode.
      mask: Unused Keras mask argument for signature compatibility.
      speaker_embedding: Optional target speaker d-vector `[batch, emb_dim]`
        when `inputs` is the raw `features` tensor.
      cosine_score: Optional frame-level cosine similarity `[batch, time, 1]`.

    Returns:
      Float32 tensor of shape `[batch, time, num_classes]` containing
      unnormalized frame-level logits.
    """
    del mask
    features, spk_emb, cos_score = self._unpack_inputs(
        inputs, speaker_embedding=speaker_embedding, cosine_score=cosine_score
    )
    x = self._prepare_backbone_input(features, spk_emb, cos_score)

    if self.config.backbone == configs.BackboneType.LSTM_V1:
      for lstm in self.lstm_layers:
        x, _, _ = lstm(x, training=training)
      assert self.post_fc is not None
      x = self.post_fc(x)
    elif self.config.backbone == configs.BackboneType.LSTM_V2:
      assert self.input_proj is not None
      x = self.input_proj(x)
      for lstm, norm in zip(self.lstm_layers, self.lstm_norms):
        x, _, _ = lstm(x, training=training)
        if norm is not None:
          x = norm(x)
    elif self.config.backbone == configs.BackboneType.CONFORMER:
      assert self.input_proj is not None
      x = self.input_proj(x)
      for block in self.conformer_blocks:
        x = block(x, training=training)

    x = self._apply_post_backbone_conditioning(
        hidden=x,
        raw_features=features,
        speaker_embedding=spk_emb,
        training=training,
    )
    return self.classifier(x)

  def call_with_prenet(
      self,
      inputs: Any,
      training: bool = False,
      speaker_embedding: Optional[tf.Tensor] = None,
      cosine_score: Optional[tf.Tensor] = None,
  ) -> tuple[tf.Tensor, Optional[tf.Tensor], Optional[tf.Tensor]]:
    """Computes `(logits, prenet_cosine_sim, prenet_embeddings)` in one pass."""
    features, spk_emb, cos_score = self._unpack_inputs(
        inputs, speaker_embedding=speaker_embedding, cosine_score=cosine_score
    )
    if not self._uses_prenet() or self.speaker_prenet is None:
      logits = self(
          inputs,
          training=training,
          speaker_embedding=speaker_embedding,
          cosine_score=cosine_score,
      )
      return logits, None, None

    x = self._prepare_backbone_input(features, spk_emb, cos_score)
    if self.config.backbone == configs.BackboneType.LSTM_V1:
      for lstm in self.lstm_layers:
        x, _, _ = lstm(x, training=training)
      assert self.post_fc is not None
      x = self.post_fc(x)
    elif self.config.backbone == configs.BackboneType.LSTM_V2:
      assert self.input_proj is not None
      x = self.input_proj(x)
      for lstm, norm in zip(self.lstm_layers, self.lstm_norms):
        x, _, _ = lstm(x, training=training)
        if norm is not None:
          x = norm(x)
    elif self.config.backbone == configs.BackboneType.CONFORMER:
      assert self.input_proj is not None
      x = self.input_proj(x)
      for block in self.conformer_blocks:
        x = block(x, training=training)

    if spk_emb is None:
      raise ValueError("speaker_embedding is required for Pre-Net modes.")
    norm_emb = layers.safe_l2_normalize(spk_emb, axis=-1)
    cos_sim, prenet_embs = self.speaker_prenet(
        features, norm_emb, training=training, return_embeddings=True
    )
    mode = self.config.conditioning_mode
    if mode == configs.ConditioningMode.FILM_COS:
      assert self.film_layer is not None
      x = self.film_layer(x, cos_sim)
    elif mode == configs.ConditioningMode.CONCAT_COS:
      x = tf.concat([x, cos_sim], axis=-1)
    elif mode == configs.ConditioningMode.FILM_DVECTOR_COS:
      assert self.film_layer is not None
      seq_len = tf.shape(x)[1]
      tiled_emb = (
          tf.tile(tf.expand_dims(norm_emb, axis=1), [1, seq_len, 1])
          if norm_emb.shape.rank == 2
          else norm_emb
      )
      x = self.film_layer(x, tf.concat([tiled_emb, cos_sim], axis=-1))
    return self.classifier(x), cos_sim, prenet_embs

  def predict_proba(
      self,
      inputs: Union[
          Mapping[str, tf.Tensor],
          tuple[tf.Tensor, ...],
          list[tf.Tensor],
          tf.Tensor,
      ],
      speaker_embedding: Optional[tf.Tensor] = None,
      cosine_score: Optional[tf.Tensor] = None,
  ) -> tf.Tensor:
    """Computes frame-level posterior probabilities."""
    logits = self(
        inputs,
        training=False,
        speaker_embedding=speaker_embedding,
        cosine_score=cosine_score,
    )
    return tf.nn.softmax(logits, axis=-1)

  def init_streaming_state(self, batch_size: int = 1) -> dict[str, Any]:
    """Returns initial recurrent/attention/conv state for streaming."""
    state: dict[str, Any] = {}
    cfg = self.config
    if cfg.backbone in (
        configs.BackboneType.LSTM_V1,
        configs.BackboneType.LSTM_V2,
    ):
      state["lstm"] = [
          (
              tf.zeros([batch_size, cfg.lstm_units], dtype=tf.float32),
              tf.zeros([batch_size, cfg.lstm_units], dtype=tf.float32),
          )
          for _ in range(cfg.lstm_num_layers)
      ]
    elif cfg.backbone == configs.BackboneType.CONFORMER:
      state["conformer"] = [
          block.init_cache(batch_size) for block in self.conformer_blocks
      ]

    if self.speaker_prenet is not None:
      state["prenet"] = self.speaker_prenet.init_cache(batch_size)

    return state

  def streaming_state_shape(self, batch_size: int = 1) -> list[int]:
    """Returns the 4-D tensor shape of the packed streaming state."""
    cfg = self.config
    if cfg.backbone in (
        configs.BackboneType.LSTM_V1,
        configs.BackboneType.LSTM_V2,
    ):
      return [batch_size, cfg.lstm_num_layers, 2, cfg.lstm_units]
    num_blocks = cfg.conformer_num_layers + (
        cfg.prenet_num_layers if self.speaker_prenet is not None else 0
    )
    conv_len = max(cfg.conformer_kernel_size - 1, 0)
    cache_len = cfg.conformer_left_context + 1 + conv_len
    max_dim = max(
        cfg.conformer_dim,
        cfg.prenet_dim if self.speaker_prenet is not None else 0,
    )
    return [batch_size, num_blocks, cache_len, max_dim]

  def pack_streaming_state(self, state: dict[str, Any]) -> tf.Tensor:
    """Packs `state` dictionary into a single 4-D float32 tensor."""
    cfg = self.config
    if cfg.backbone in (
        configs.BackboneType.LSTM_V1,
        configs.BackboneType.LSTM_V2,
    ):
      layers_packed = [
          tf.stack([h, c], axis=1) for h, c in state["lstm"]
      ]
      return tf.stack(layers_packed, axis=1)

    max_dim = max(
        cfg.conformer_dim,
        cfg.prenet_dim if self.speaker_prenet is not None else 0,
    )
    all_caches = list(state["conformer"])
    if self.speaker_prenet is not None and "prenet" in state:
      all_caches.extend(state["prenet"])

    packed_blocks = []
    for attn_c, valid_c, conv_c in all_caches:
      dim = attn_c.shape[-1]
      valid_row = tf.tile(
          tf.expand_dims(tf.cast(valid_c, tf.float32), axis=-1),
          [1, 1, dim],
      )
      blk = tf.concat([attn_c, valid_row, conv_c], axis=1)
      if dim < max_dim:
        blk = tf.pad(blk, [[0, 0], [0, 0], [0, max_dim - dim]])
      packed_blocks.append(blk)
    return tf.stack(packed_blocks, axis=1)

  def unpack_streaming_state(self, state_tensor: tf.Tensor) -> dict[str, Any]:
    """Unpacks a 4-D float32 `state_tensor` into a `state` dictionary."""
    cfg = self.config
    state: dict[str, Any] = {}
    if cfg.backbone in (
        configs.BackboneType.LSTM_V1,
        configs.BackboneType.LSTM_V2,
    ):
      state["lstm"] = [
          (state_tensor[:, i, 0, :], state_tensor[:, i, 1, :])
          for i in range(cfg.lstm_num_layers)
      ]
      return state

    left = cfg.conformer_left_context
    conformer_caches = []
    for i in range(cfg.conformer_num_layers):
      blk = state_tensor[:, i, :, : cfg.conformer_dim]
      attn_c = blk[:, :left, :]
      valid_c = tf.cast(tf.round(blk[:, left, 0:1]), tf.int32)
      conv_c = blk[:, left + 1:, :]
      conformer_caches.append((attn_c, valid_c, conv_c))
    state["conformer"] = conformer_caches

    if self.speaker_prenet is not None:
      prenet_caches = []
      for j in range(cfg.prenet_num_layers):
        idx = cfg.conformer_num_layers + j
        blk = state_tensor[:, idx, :, : cfg.prenet_dim]
        attn_c = blk[:, :left, :]
        valid_c = tf.cast(tf.round(blk[:, left, 0:1]), tf.int32)
        conv_c = blk[:, left + 1:, :]
        prenet_caches.append((attn_c, valid_c, conv_c))
      state["prenet"] = prenet_caches
    return state

  def _run_lstm_step(
      self,
      lstm: tf.keras.layers.LSTM,
      x: tf.Tensor,
      prev_state: Optional[tuple[tf.Tensor, tf.Tensor]] = None,
  ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Runs an LSTM layer with batched input pre-projection across time."""
    if not lstm.built:
      lstm.build(x.shape)
    cell = lstm.cell
    batch_size = tf.shape(x)[0]
    if prev_state is None:
      h = tf.zeros([batch_size, cell.units], dtype=x.dtype)
      c = tf.zeros([batch_size, cell.units], dtype=x.dtype)
    else:
      h, c = prev_state

    x_proj = tf.matmul(x, cell.kernel) + cell.bias
    static_steps = x.shape[1]
    if static_steps is not None and static_steps <= 64:
      outputs = []
      for t in range(static_steps):
        z = x_proj[:, t, :] + tf.matmul(h, cell.recurrent_kernel)
        i, f, c_cand, o = tf.split(z, 4, axis=-1)
        c = tf.sigmoid(f) * c + tf.sigmoid(i) * tf.tanh(c_cand)
        h = tf.sigmoid(o) * tf.tanh(c)
        outputs.append(tf.expand_dims(h, axis=1))
      return tf.concat(outputs, axis=1), h, c

    x_time = tf.transpose(x_proj, [1, 0, 2])

    def _scan_fn(
        states: tuple[tf.Tensor, tf.Tensor], x_t: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
      h_prev, c_prev = states
      z = x_t + tf.matmul(h_prev, cell.recurrent_kernel)
      i, f, c_cand, o = tf.split(z, 4, axis=-1)
      c_new = tf.sigmoid(f) * c_prev + tf.sigmoid(i) * tf.tanh(c_cand)
      h_new = tf.sigmoid(o) * tf.tanh(c_new)
      return (h_new, c_new)

    h_seq, c_seq = tf.scan(_scan_fn, x_time, initializer=(h, c))
    return tf.transpose(h_seq, [1, 0, 2]), h_seq[-1], c_seq[-1]

  def stream_step(
      self,
      features: tf.Tensor,
      speaker_embedding: Optional[tf.Tensor],
      state: dict[str, Any],
      cosine_score: Optional[tf.Tensor] = None,
  ) -> tuple[tf.Tensor, tf.Tensor, dict[str, Any]]:
    """Executes one streaming step over a frame or chunk of frames.

    Args:
      features: Float32 tensor `[batch, step_frames, feature_dim]`.
      speaker_embedding: Optional float32 tensor `[batch, emb_dim]`.
      state: State dictionary created by `init_streaming_state`.
      cosine_score: Optional float32 tensor `[batch, step_frames, 1]`.

    Returns:
      Tuple `(logits, probs, new_state)`.
    """
    features = tf.convert_to_tensor(features, dtype=tf.float32)
    if speaker_embedding is not None:
      speaker_embedding = tf.convert_to_tensor(
          speaker_embedding, dtype=tf.float32
      )
    if cosine_score is not None:
      cosine_score = tf.convert_to_tensor(cosine_score, dtype=tf.float32)

    x = self._prepare_backbone_input(features, speaker_embedding, cosine_score)
    new_state: dict[str, Any] = {}

    if self.config.backbone == configs.BackboneType.LSTM_V1:
      new_lstm_states = []
      for lstm, prev_state in zip(self.lstm_layers, state["lstm"]):
        x, h, c = self._run_lstm_step(lstm, x, prev_state)
        new_lstm_states.append((h, c))
      new_state["lstm"] = new_lstm_states
      assert self.post_fc is not None
      x = self.post_fc(x)

    elif self.config.backbone == configs.BackboneType.LSTM_V2:
      assert self.input_proj is not None
      x = self.input_proj(x)
      new_lstm_states = []
      for lstm, norm, prev_state in zip(
          self.lstm_layers, self.lstm_norms, state["lstm"]
      ):
        x, h, c = self._run_lstm_step(lstm, x, prev_state)
        if norm is not None:
          x = norm(x)
        new_lstm_states.append((h, c))
      new_state["lstm"] = new_lstm_states

    elif self.config.backbone == configs.BackboneType.CONFORMER:
      assert self.input_proj is not None
      x = self.input_proj(x)
      new_conformer_caches = []
      for block, (attn_c, valid_c, conv_c) in zip(
          self.conformer_blocks, state["conformer"]
      ):
        x, new_attn_c, new_valid_c, new_conv_c = block.stream_step(
            x, attn_c, valid_c, conv_c
        )
        new_conformer_caches.append((new_attn_c, new_valid_c, new_conv_c))
      new_state["conformer"] = new_conformer_caches

    mode = self.config.conditioning_mode
    if mode == configs.ConditioningMode.FILM_DVECTOR:
      assert speaker_embedding is not None
      assert self.film_layer is not None
      norm_emb = layers.safe_l2_normalize(speaker_embedding, axis=-1)
      x = self.film_layer(x, norm_emb)
    elif mode in (
        configs.ConditioningMode.FILM_COS,
        configs.ConditioningMode.CONCAT_COS,
        configs.ConditioningMode.FILM_DVECTOR_COS,
    ):
      assert speaker_embedding is not None
      assert self.speaker_prenet is not None
      norm_emb = layers.safe_l2_normalize(speaker_embedding, axis=-1)
      cos_sim, new_prenet_caches = self.speaker_prenet.stream_step(
          features, norm_emb, state["prenet"]
      )
      new_state["prenet"] = new_prenet_caches
      if mode == configs.ConditioningMode.FILM_COS:
        assert self.film_layer is not None
        x = self.film_layer(x, cos_sim)
      elif mode == configs.ConditioningMode.CONCAT_COS:
        x = tf.concat([x, cos_sim], axis=-1)
      elif mode == configs.ConditioningMode.FILM_DVECTOR_COS:
        assert self.film_layer is not None
        seq_len = tf.shape(x)[1]
        tiled_emb = tf.tile(tf.expand_dims(norm_emb, axis=1), [1, seq_len, 1])
        modulator = tf.concat([tiled_emb, cos_sim], axis=-1)
        x = self.film_layer(x, modulator)

    logits = self.classifier(x)
    probs = tf.nn.softmax(logits, axis=-1)
    return logits, probs, new_state

  def step_frame(
      self,
      feature_frame: Union[tf.Tensor, Any],
      speaker_embedding: Optional[Union[tf.Tensor, Any]] = None,
      state: Optional[dict[str, Any]] = None,
      cosine_score: Optional[Union[tf.Tensor, Any]] = None,
  ) -> tuple[tf.Tensor, dict[str, Any]]:
    """Executes one streaming frame step and returns `(probs_1d, new_state)`."""
    feat = tf.convert_to_tensor(feature_frame, dtype=tf.float32)
    if feat.shape.rank == 1:
      feat = tf.reshape(feat, [1, 1, -1])
    elif feat.shape.rank == 2:
      feat = tf.expand_dims(feat, axis=1)
    batch_size = int(feat.shape[0] or 1)
    if state is None:
      state = self.init_streaming_state(batch_size=batch_size)
    spk = None
    if speaker_embedding is not None:
      spk = tf.convert_to_tensor(speaker_embedding, dtype=tf.float32)
      if spk.shape.rank == 1:
        spk = tf.expand_dims(spk, axis=0)
    cos = None
    if cosine_score is not None:
      cos = tf.convert_to_tensor(cosine_score, dtype=tf.float32)
      cos = tf.reshape(cos, [batch_size, 1, 1])
    _, probs, new_state = self.stream_step(
        feat, speaker_embedding=spk, state=state, cosine_score=cos
    )
    return tf.squeeze(probs, axis=[0, 1]), new_state
