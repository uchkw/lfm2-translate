import re
from typing import Tuple, Dict, Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from . import DEFAULT_MODEL_ID
from .util import is_japanese


def prepare_inputs(tokenizer, text: str) -> Tuple[Dict[str, Any], int, str, int | None]:
    """Prepare tokenized inputs using the model's chat template if available.

    Returns (inputs, prompt_len, direction, eos_token_id)
    - inputs: dict suitable for passing to model.generate
    - prompt_len: token length of the prompt (for decoder-only slicing)
    - direction: "ja->en" or "en->ja"
    - eos_token_id: ID for assistant end token if available, else tokenizer.eos_token_id or None
    """
    direction = "ja->en" if is_japanese(text) else "en->ja"
    system_prompt = "Translate to English." if direction == "ja->en" else "Translate to Japanese."

    # Try chat template first (required by LFM2-ENJP-MT)
    try:
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(prompt, return_tensors="pt")
        prompt_len = enc["input_ids"].shape[-1]
        # Prefer the ChatML end token if present
        eos_token_id = None
        try:
            eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(eos_token_id, list):
                eos_token_id = eos_token_id[0] if eos_token_id else None
        except Exception:
            eos_token_id = None
        if eos_token_id is None or eos_token_id < 0:
            eos_token_id = getattr(tokenizer, "eos_token_id", None)
        return enc, prompt_len, direction, eos_token_id
    except Exception:
        pass

    # Fallback: plain instruction prompt
    if direction == "ja->en":
        prompt = (
            "Translate to English.\n"
            f"Text: {text}\n"
            "Translation:"
        )
    else:
        prompt = (
            "Translate to Japanese.\n"
            f"Text: {text}\n"
            "Translation:"
        )
    enc = tokenizer(prompt, return_tensors="pt")
    prompt_len = enc["input_ids"].shape[-1]
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    return enc, prompt_len, direction, eos_token_id


def load_model_and_tokenizer(model_id: str = DEFAULT_MODEL_ID, trust_remote_code: bool = False):
    """Load tokenizer and either a Seq2Seq or Causal LM model.

    Tries Seq2Seq first, then falls back to CausalLM. Returns
    (tokenizer, model, is_enc_dec: bool, device: str).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)

    model = None
    is_enc_dec = False
    seq2seq_error = None
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        is_enc_dec = True
    except Exception as e:
        seq2seq_error = e
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=trust_remote_code)
            is_enc_dec = bool(getattr(model.config, "is_encoder_decoder", False))
        except Exception as e2:
            # Surface both errors for easier debugging.
            raise RuntimeError(
                f"Failed to load model '{model_id}'.\n\n"
                f"Seq2Seq load error: {seq2seq_error}\n\nCausalLM load error: {e2}"
            )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, is_enc_dec, device


def generate_translation(tokenizer, model, is_enc_dec: bool, device: str, inputs: Dict[str, Any], prompt_len: int, eos_token_id: int | None) -> str:
    """Generate translation for the given prompt using the provided model.

    For encoder-decoder models, decode the whole generated sequence.
    For decoder-only models, decode only the new tokens beyond the prompt.
    """
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        gen_kwargs = dict(
            max_new_tokens=128,
            num_beams=1,
            do_sample=False,
            pad_token_id=(getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None)),
        )
        if eos_token_id is not None:
            gen_kwargs["eos_token_id"] = eos_token_id
        generated = model.generate(**inputs, **gen_kwargs)

    if is_enc_dec:
        text = tokenizer.decode(generated[0], skip_special_tokens=True)
    else:
        # For causal models, strip the prompt from the decoded output
        new_tokens = generated[0][prompt_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Post-process: keep the first non-empty line, and clean common labels
    text = text.strip()
    if not text:
        return text

    # Remove leading labels like "Translation:", "翻訳:", etc.
    text = re.sub(r"^(Translation|翻訳)\s*:\s*", "", text, flags=re.IGNORECASE)
    # Remove common bullet prefixes or numbering at line start
    text = re.sub(r"^\s*[-•]\s*", "", text)
    text = re.sub(r"^\s*\d+\.\s*", "", text)
    # Often models produce extra notes; pick the first non-empty line.
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return text
