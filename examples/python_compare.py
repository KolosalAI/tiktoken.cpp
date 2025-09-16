#!/usr/bin/env python3
import sys
import regex
import base64

try:
    import tiktoken
except ImportError:
    print("Please install `tiktoken` (pip install tiktoken).", file=sys.stderr)
    sys.exit(1)

# Usage:
#   python3 python_compare.py <encoding_name> "your text"
# Example:
#   python3 python_compare.py cl100k_base "hello world"
#   python3 python_compare.py gpt2 "hello world"

def main():
    if len(sys.argv) < 3:
        print("usage: python_compare.py <encoding> <text>")
        print("example: python_compare.py cl100k_base 'hello world'")
        sys.exit(2)

    enc_name = sys.argv[1]
    text = sys.argv[2]

    enc = tiktoken.get_encoding(enc_name)
    print(f"Encoding: {enc_name}")
    print(f"Text: {text}")

    toks = enc.encode(text)
    print("Tokens:", toks)

    b = enc.decode_bytes(toks)
    print("Decoded bytes:", b)
    print("Decoded text:", b.decode("utf-8", errors="replace"))

    stable, completions = enc.encode_with_unstable(text)
    print("Stable tokens:", stable)
    print("#Completions:", len(completions))
    if len(completions) > 0:
        # show only first few
        print("First completions:", completions[:5])

    # Show token byte values (first 10), comparable to C++ token_byte_values()
    tbv = enc.token_byte_values()
    print("token_byte_values[0:10] lens:", [len(x) for x in tbv[:10]])

if __name__ == "__main__":
    main()
