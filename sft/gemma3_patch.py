# gemma3_patch.py
import inspect
import torch

def patch_gemma3_rotary_kwarg():
    """
    Patch NeMo Gemma3SelfAttention.forward to:
      - accept (and ignore/translate) rotary_pos_cos_sin kwarg
      - ensure rotary_pos_emb is a tuple (local, global) when Gemma3 expects it
    Must run in every torchrun worker BEFORE model construction.
    """
    from nemo.collections.llm.gpt.model.gemma3 import Gemma3SelfAttention

    old_forward = Gemma3SelfAttention.forward

    # Don't double-patch
    if getattr(Gemma3SelfAttention.forward, "_gemma3_rotary_kwarg_patched", False):
        return

    def _to_tuple_if_stacked(x):
        # Many implementations return rope as a stacked tensor [2, ...]
        # but Gemma3SelfAttention in your build asserts it is a tuple.
        if isinstance(x, torch.Tensor) and x.dim() >= 1 and x.shape[0] == 2:
            return (x[0], x[1])
        return x

    def new_forward(self, *args, **kwargs):
        # 1) swallow unexpected kwarg (newer mcore / TE may pass it)
        if "rotary_pos_cos_sin" in kwargs:
            # Best-effort translation:
            # If caller didn't provide rotary_pos_emb, use cos_sin payload as rotary_pos_emb.
            rpcs = kwargs.pop("rotary_pos_cos_sin")
            if "rotary_pos_emb" not in kwargs or kwargs["rotary_pos_emb"] is None:
                kwargs["rotary_pos_emb"] = rpcs

        # 2) normalize rotary_pos_emb into a tuple if Gemma3 expects tuple
        if "rotary_pos_emb" in kwargs and kwargs["rotary_pos_emb"] is not None:
            kwargs["rotary_pos_emb"] = _to_tuple_if_stacked(kwargs["rotary_pos_emb"])

        # Some call sites might pass rotary_pos_cos/rotary_pos_sin too; Gemma3 sometimes asserts those are None.
        # We leave them alone unless you tell me your Gemma3 forward asserts otherwise.

        return old_forward(self, *args, **kwargs)

    new_forward._gemma3_rotary_kwarg_patched = True
    Gemma3SelfAttention.forward = new_forward
