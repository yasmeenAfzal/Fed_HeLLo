Unmodified copies from TNI-playground/Fed-PLoRA @ 778c69b (the Fed-PLoRA submodule), used ONLY as the reference in
tests/test_fedplora.py (forward / gradient equivalence of the port, and the server aggregator). Not imported by any
engine. plora_func/layer.py carries its upstream Apache-2.0 header (derived from HuggingFace peft).

  plora_func/layer.py                 = Fed-PLoRA/plora_func/layer.py
  plora_func/tensor_buffer.py         = Fed-PLoRA/plora_func/tensor_buffer.py   (imported by layer.py)
  utils/fedplora_global_aggregator.py = Fed-PLoRA/utils/global_aggregator.py
  plora_func/__init__.py              = empty, as upstream

sha256 values are checked by the test.
