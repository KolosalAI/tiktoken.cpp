# Examples

This folder contains a minimal C++ example using the public header `tiktoken.hpp`,
plus a Python script using original `tiktoken` to compare results.

- `cpp_basic.cpp` — Loads a `.tiktoken` BPE file, registers an encoding, and encodes/decodes text.
- `python_compare.py` — Uses Python `tiktoken` to run the same operations for comparison.

Notes:
- The C++ example expects a local `.tiktoken` BPE file path (e.g., `cl100k_base.tiktoken`).
- Special tokens must be supplied in the example; adjust as needed for other encodings.
