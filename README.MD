*This project has been created as part of the 42 curriculum by hevieira.*

# Call Me Maybe

## Description

This project turns natural-language requests into structured function
calls. Given "What is the sum of 2 and 3?", it does not answer 5: it
outputs the function to call and its typed arguments:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

It uses the small Qwen/Qwen3-0.6B model, which on its own often fails to
write valid JSON. The program uses **constrained decoding**: at every
step, tokens that would break the JSON or the schema are forbidden, so
the output is always valid JSON that matches `functions_definition.json`.
The model still decides the content (which function, which values).

## Instructions

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/), and
internet access on the first run (the model is downloaded from
Hugging Face).

```
make install      # uv sync
make run          # reads data/input/, writes data/output/function_calls.json
make debug        # runs under pdb
make lint         # flake8 + mypy
make clean        # removes caches
```

Custom paths:

```
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

**On a 42 computer**, the home folder is too small for the model. Clone
the project in `sgoinfre` and keep the caches there before running:

```
export HF_HOME="$PWD/.cache/huggingface"
export UV_CACHE_DIR="$PWD/.cache/uv"
```

## Example usage

Input (`data/input/function_calling_tests.json`):

```json
[{"prompt": "Greet shrek"}, {"prompt": "What is the square root of 16?"}]
```

Output (`data/output/function_calls.json`):

```json
[
  {"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}},
  {"prompt": "What is the square root of 16?", "name": "fn_get_square_root", "parameters": {"a": 16.0}}
]
```

## Algorithm explanation

An LLM writes text one token at a time. For each step it returns a score
(logit) for every token of its vocabulary (about 150,000), and normally
the highest score wins. Constrained decoding removes the tokens that are
not allowed before choosing: the program goes through the tokens from the
highest score down and takes the first one the rules accept. This is the
same as setting the score of every forbidden token to -infinity and
taking the maximum.

For each prompt:

1. **Token table (once, at startup).** Every token id from the
   vocabulary file is decoded to its text (`build_table`). This is needed
   to know what text a token would add.
2. **Prompt.** The model receives the list of functions (name, parameter
   types, description), the request written as a JSON string, and the
   start of the answer: `{"name": "`.
3. **Function name.** Only tokens that continue the text towards one of
   the existing function names are allowed (`check_choice`). The model's
   scores decide which name is completed, so the LLM chooses the function.
4. **Fixed parts are forced.** Text that never changes, such as
   `", "parameters": {"a": `, is added by the program instead of being
   generated. The model only generates the values.
5. **Values.** Each value is generated with a check that says if the
   text so far is INVALID, PARTIAL (could still become valid) or COMPLETE:
   - `number` / `integer`: digits, one `-` at the start, and one `.` for
     numbers only (`check_number`);
   - `string` (and any other type): the text must be valid inside a JSON
     string, including escapes such as `\\` and `\"` (`check_string`);
   - `boolean`: only `true` or `false`.
   A value can only end (with `"`, `,` or `}`) when it is COMPLETE.
6. **Output.** Values are converted to Python types (`float` for number,
   `int` for integer) and written with `json.dump`, so the file is always
   valid JSON.

Nothing depends on the example functions: names, parameters and types
are read from the definitions file.

## Design decisions

- **Few files, one decoding loop.** `generate` in `decoding.py` is the
  only place that talks to the model during generation. Each type only
  needs a small check function, which keeps the code short and easy to
  test.
- **The vocabulary is decoded once.** Decoding 150,000 tokens is slow,
  so it is done at startup and reused for every step.
- **The JSON skeleton is forced, not generated.** It is always the same,
  so forcing it is faster and cannot go wrong.
- **The request is shown as a JSON string** (`json.dumps(prompt)`). The
  model copies values from the request, so a request that is already
  escaped (`C:\\Users`, `\"hello\"`) makes copying it produce correct
  JSON.
- **Stop tokens are matched by prefix.** Qwen often merges a closing
  quote with the next character (`",`, `"}`), so a token that starts
  with a stop character ends the value.
- **Unknown types are generated as strings**, so a new type in the
  definitions file never stops the program.
- **Pydantic validates the input files** before the model is loaded, so
  bad input gives a clear error message immediately.
- **One output entry per prompt.** If generation fails for a prompt, a
  warning is printed and an entry with default values is still written,
  so the output always has the same number of entries as the input.
- **Greedy choice (highest score).** There is no randomness, so every
  run gives the same output.

## Performance analysis

- **Reliability:** every output is valid, parseable JSON with exactly the
  keys `prompt`, `name` and `parameters`, existing function names, all
  parameters present and the right types. This is guaranteed by the
  constrained decoding, not by the model.
- **Speed:** about 2 minutes for the 11 public prompts on a laptop CPU,
  including about 12 seconds to load the model. Well under the 5-minute
  limit.

## Challenges faced

- **Merged stop tokens.** Qwen's vocabulary has tokens like `",` and
  `}}`. At first only an exact `"` or `,` could end a value, so when the
  model wanted `",` the string kept going and numbers got extra digits.
  Fixed by accepting any token that starts with a stop character.
- **Numbers came out as `null`.** While reorganising `read_value`, the
  `return` of the number branch was lost, so Python returned `None`.
  Found by reading the output file; fixed with one `if` per type.
- **Backslashes and quotes.** Values like `C:\Users\john\config.ini` or
  `Say "hello"` must be escaped in JSON. `check_string` now accepts only
  valid JSON string content, the value is decoded with `json.loads`, and
  the request is shown to the model already escaped so it copies it
  correctly.
- **Regex content.** The small model sometimes copies a literal value
  instead of writing a general pattern. Fixing this would mean tailoring
  the prompt or the code to the example tests, which the subject
  forbids, so it is documented as a known limitation.

## Testing strategy

- **Error cases:** missing input file, invalid JSON, a file that is not
  a JSON array, an empty function list, an empty prompt list (writes
  `[]`), and an output path that cannot be written. Each one prints a
  clear one-line error, with no traceback.
- **Special characters:** backslashes, quotes, braces and apostrophes in
  string values (private set), large and decimal numbers
  (`1234567.89`, `0.0375`).
- **Code quality:** `make lint` (flake8 and mypy) and `mypy --strict`
  pass.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face: summary of the tokenizers (BPE)](https://huggingface.co/docs/transformers/tokenizer_summary)
- [Efficient Guided Generation for Large Language Models (Willard & Louf, 2023)](https://arxiv.org/abs/2307.09702):
  the idea behind constrained decoding
- [LMSYS: Fast JSON decoding with a compressed finite state machine](https://lmsys.org/blog/2024-02-05-compressed-fsm/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Python `json` module](https://docs.python.org/3/library/json.html)
