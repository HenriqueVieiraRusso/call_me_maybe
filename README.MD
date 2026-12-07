*This project has been created as part of the 42 curriculum by hevieira.*

# Call Me Maybe

## Description

This project turns natural-language requests into function calls. For
"What is the sum of 2 and 3?" it does not answer 5; it outputs the
function to call and its typed arguments:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

It uses the small Qwen/Qwen3-0.6B model with **constrained decoding**:
tokens that would break the JSON or the schema are forbidden, so the
output is always valid JSON, while the model still chooses the content.

## Instructions

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/), and internet
access on the first run (the model, about 1.5 GB, is downloaded).

### Installing on a 42 school computer

The home folder is too small, so everything (project, uv, Python, the
packages and the model) is kept in `sgoinfre`.

1. Clone the project and enter it:

   ```
   cd /sgoinfre/$USER
   git clone <repository URL> call_me_maybe
   cd call_me_maybe
   ```

2. Install uv (once per account) and make the terminal find it:

   ```
   curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/sgoinfre/$USER/.local/bin sh
   export PATH="/sgoinfre/$USER/.local/bin:$PATH"
   uv --version
   ```

3. Keep every download in `sgoinfre`, in one place per account, so it is
   downloaded only once and shared by every project:

   ```
   export UV_PYTHON_INSTALL_DIR="/sgoinfre/$USER/.local/share/uv/python"
   export UV_CACHE_DIR="/sgoinfre/$USER/.cache/uv"
   export HF_HOME="/sgoinfre/$USER/.cache/huggingface"
   export PIP_CACHE_DIR="/sgoinfre/$USER/.cache/pip"
   export HF_HUB_DISABLE_XET=1
   export HF_HUB_DOWNLOAD_TIMEOUT=60
   ```

   The last two lines make the model download use a normal, faster
   connection and wait longer before timing out on a slow network.

4. Install the dependencies and run (the first run downloads the model):

   ```
   make install
   make run
   ```

`export` only lasts in the current terminal. In a new terminal, repeat
the `export PATH` line and step 3, then `make run`.

The first `make` and `make run` download several GB (packages and the
model). This depends on the network and is not part of the running time.
If the download times out, run `make run` again: it continues where it
stopped.

### Installing on a personal computer

```
curl -LsSf https://astral.sh/uv/install.sh | sh

make            # installs the dependencies (uv sync)
make run
```

### Makefile rules

```
make install    # uv sync
make run        # data/input/ -> data/output/function_calls.json
make lint       # flake8 + mypy
make debug      # run under pdb
make clean      # remove caches
```

## Example usage

```
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

Input `[{"prompt": "Greet shrek"}]` gives
`[{"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}}]`.

## Algorithm explanation

For each step, the model returns a score (logit) for each of its ~150,000
tokens. Every token that would break the rules is excluded, as if its
score were **-infinity**, and the highest-scoring allowed token is taken.

1. At startup, every token id from the vocabulary file is decoded to its
   text (`build_table`), to know what each token would add.
2. The model receives the function list, the request, and `{"name": "`.
3. The function name: only tokens leading to an existing name are
   allowed (`check_choice`), so the LLM chooses among real functions.
4. The fixed JSON parts (`", "parameters": {"a": `) are added by the
   program; the model only generates the values.
5. Each value follows the rule for its kind (`check`): `number` and
   `integer` (`check_number`), `boolean` and `enum` values
   (`check_choice`), strings: any text without `"` (`check_string`). A
   value can only end when it is complete.
6. Values are converted (`float` for number, `int` for integer) and
   written with `json.dump`, so the file is always valid JSON.

## Design decisions

- One decoding loop (`generate`) and one small rule per kind of value.
- Function names and enum values share the same rule: one value from a
  fixed list.
- The vocabulary is decoded once; the JSON skeleton is forced.
- Stop tokens are matched by prefix, because Qwen merges quotes with
  other characters (`",`).
- The model runs on the CPU, so it behaves the same on every computer.
- Pydantic validates the inputs; unknown types are treated as strings.
- Every prompt gets an entry: if decoding fails, defaults are written.

## Performance analysis

- **Reliability:** 100% valid JSON with the right keys and types,
  guaranteed by the decoding.
- **Accuracy:** the right function every time on all test sets.
  Arguments: 9/11 on the provided examples, 8/11 on a second set of 11
  prompts, 10/10 on reworded prompts ("add 2 and 3", "sqrt 2"). Misses
  are model choices (a regex `34` instead of a pattern, a missing `/`)
  or values containing quotes, which are not supported.
- **Speed:** about 1 min 45 s for 11 prompts on a 42 computer's CPU.

## Challenges faced

- **Merged stop tokens** (`",`) made strings run on; fixed by matching
  stops by prefix.
- **`null` numbers** came from a lost `return`; fixed with one `if` per
  type.
- **GPU computers** need `accelerate`, a forbidden Hugging Face package;
  fixed by always loading the model on the CPU.
- **Number types:** `number` must be `2.0`, not `2`, so it always goes
  through `float()`.
- **Regex content** is the model's weak spot; fixing it would mean
  tailoring the code to the examples, so it is a known limitation.

## Testing strategy

- Answers checked by calling the real functions with the generated
  arguments, on the provided examples and on a second set of 11 prompts.
- Reworded and edge-case prompts: empty, large numbers, special
  characters, ambiguous, matching no function.
- Error cases: missing or invalid input files, wrong structure, missing
  fields, empty lists, unwritable output; all give clear messages.
- An `enum` parameter, renamed functions, and `make lint` / `mypy --strict`.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Efficient Guided Generation for LLMs (Willard & Louf, 2023)](https://arxiv.org/abs/2307.09702)
- [Hugging Face: tokenizers summary](https://huggingface.co/docs/transformers/tokenizer_summary)
- [Pydantic](https://docs.pydantic.dev/) and [uv](https://docs.astral.sh/uv/) documentation
