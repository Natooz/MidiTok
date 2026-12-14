========================
Attribute Controls
========================

Attribute controls describe a track or bar before its musical events.
A causal model can use these tokens to condition the notes it generates.
For example, set ``ac_note_density_bar=True`` in
:class:`miditok.TokenizerConfig` and inspect ``tokenizer.attribute_controls``
for the available controls. Pass the selected track, control and bar indexes
to ``encode`` with ``attribute_controls_indexes``.

Use :class:`miditok.TokTrainingIterator` for tokenizer training and
:class:`miditok.pytorch_data.DatasetMIDI` for model training.

.. automodule:: miditok.attribute_controls
    :members:

Using custom attribute controls
-------------------------------

Subclass :class:`miditok.attribute_controls.AttributeControl` for track-level
controls or :class:`miditok.attribute_controls.BarAttributeControl` for
bar-level controls. Implement ``compute`` or ``_compute_on_bar``, respectively.
Register the instance with :meth:`miditok.MusicTokenizer.add_attribute_control`.
