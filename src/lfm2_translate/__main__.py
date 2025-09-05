import argparse
import sys

from . import DEFAULT_MODEL_ID


def main():
    parser = argparse.ArgumentParser(description="JA↔EN translator using LFM2-350M-ENJP-MT")
    parser.add_argument(
        "text",
        type=str,
        nargs="?",
        help="Input text to translate (English or Japanese). If omitted, reads from stdin.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model id to use (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing custom code from the model repository (default: disabled)",
    )
    args = parser.parse_args()

    # Determine input text: argument takes precedence; otherwise read from stdin when piped.
    if args.text is None or args.text == "-":
        if sys.stdin.isatty():
            parser.error("No input provided. Pass TEXT as an argument or pipe text via stdin.")
        raw = sys.stdin.read()
        text = raw.strip()
    else:
        text = args.text.strip()
    if not text:
        parser.error("Empty input. Provide non-empty text.")

    # Lazy import heavy dependencies so that `--help` works without them
    from .core import (
        load_model_and_tokenizer,
        prepare_inputs,
        generate_translation,
    )

    tokenizer, model, is_enc_dec, device = load_model_and_tokenizer(
        args.model,
        trust_remote_code=bool(args.trust_remote_code),
    )
    enc_inputs, prompt_len, _direction, eos_token_id = prepare_inputs(tokenizer, text)
    result = generate_translation(tokenizer, model, is_enc_dec, device, enc_inputs, prompt_len, eos_token_id)
    # Print only the translation
    print(result)


if __name__ == "__main__":
    main()
