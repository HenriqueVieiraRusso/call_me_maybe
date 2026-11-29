*This project has been created as part of the 42 curriculum by <login>.*

# Call Me Maybe

## Description

This project turns natural-language requests into structured function
calls. Given "What is the sum of 40 and 2?" it does not answer 42; it
outputs the function name (`fn_add_numbers`) and typed arguments
(`{"a": 40.0, "b": 2.0}`). It uses the small Qwen/Qwen3-0.6B model with
constrained decoding, so the output is always valid JSON that matches
the schema in `functions_definition.json`, even though the model is
small and unreliable at free-form JSON.

## Instructions

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/), internet
access on the first run (the model is downloaded from Hugging Face).

```
make install      # uv sync
make run          # uses data/input/ and writes data/output/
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

## Example usage

Input prompt: `Reverse the string 'hello'`

Output entry:

```json
{
  "prompt": "Reverse the string 'hello'",
  "name": "fn_reverse_string",
  "parameters": {"s": "hello"}
}
```

## Algorithm explanation

At each step the model returns one score (logit) per vocabulary token.
Before choosing the next token, every token that would break the
required structure gets a score of -infinity, and the highest remaining
token is picked (masked argmax). The model never writes anything
illegal, but it still decides the content.

1. **Setup (once).** Every token id is decoded to its real text, giving
   a table `id -> text` and its reverse. This avoids working with
   byte-level markers like `Ġ`, and tokens that decode to nothing
   usable (special tokens, partial characters) are never allowed.
2. **Prompt.** The prompt lists the available functions with their
   parameter types and descriptions, then the request, then opens the
   answer with `{"name": "`.
3. **Function name.** Only tokens that continue the text towards one of
   the known function names (followed by a closing quote) are allowed.
   The model's scores decide which name is completed.
4. **Fixed skeleton.** Text such as `, "parameters": {"a": ` is forced
   into the context rather than generated, so the model only decides
   values.
5. **Numbers.** Only tokens made of digits, `.` and `-` that keep a
   valid JSON number prefix are allowed. The model may only stop (by
   choosing `,` or `}`) once the number is complete.
6. **Strings.** Printable tokens without a quote are allowed until the
   model chooses a closing quote.
7. **Booleans** are chosen between `true` and `false`.
8. **Output.** Results are written with `json.dump`, which handles
   escaping, so the file is always valid JSON.

Parameter names and types are read from the definitions file, so
nothing depends on the example functions.

## Design decisions

- <Why a single decoder module and a small number of files.>
- <Why the vocabulary is decoded once at startup (speed).>
- <Why the skeleton text is forced instead of generated.>
- <Why pydantic models validate the input files.>
- <Any other choice you made and can defend in the review.>

## Performance analysis

- **Accuracy:** <correct function and arguments out of N prompts, from
  your own tests.>
- **Speed:** <total time for the full test file and the machine used
  (CPU/GPU).>
- **Reliability:** <outputs parsed as valid JSON out of N; behaviour on
  missing or invalid input files.>

## Challenges faced

- <Real difficulties you met and how you solved them, e.g. regex
  generation by the small model, string escaping, speed.>

## Testing strategy

- <What you tested: the provided examples, a different function set,
  missing file, invalid JSON, empty prompt list, special characters,
  large numbers.>
- <How you checked output: JSON validity, key names, types.>

## Resources

- Qwen3 model card on Hugging Face.
- Documentation of pydantic, uv, flake8 and mypy.
- Articles and tutorials on constrained decoding and tokenization:
  <list the ones you actually read>.

**Use of AI:** <State honestly which tasks you used AI for (for example:
explaining tokenization and logits, reviewing code, drafting
boilerplate such as the Makefile) and which parts you wrote and
understood yourself.>
