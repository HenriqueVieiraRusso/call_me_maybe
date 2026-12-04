#!/bin/bash
# Runs the error and edge cases from the evaluation sheet.
# Usage: from your project folder:  bash test_errors.sh
# Every case must print a clear message and never a Python traceback.

T=/tmp/cmm_tests
rm -rf "$T" && mkdir -p "$T"
DEFS=data/input/functions_definition.json
TESTS=data/input/function_calling_tests.json

run() {
    echo
    echo "=== $1"
    shift
    uv run python -m src "$@" 2>&1 | grep -v -E "Loading weights|HF_TOKEN"
    echo "exit code: ${PIPESTATUS[0]}"
}

# --- input files: missing / invalid JSON / wrong shape -------------------
run "1. missing functions file" --functions_definition "$T/nope.json"
run "2. missing prompts file" --input "$T/nope.json"

echo '[{"name": "fn_a",' > "$T/broken.json"
run "3. invalid JSON in functions file" --functions_definition "$T/broken.json"
run "4. invalid JSON in prompts file" --input "$T/broken.json"

echo '{"prompt": "hi"}' > "$T/object.json"
run "5. prompts file is not a JSON array" --input "$T/object.json"

echo '' > "$T/empty_file.json"
run "6. empty prompts file (0 bytes)" --input "$T/empty_file.json"

# --- function definitions: missing / wrong ------------------------------
echo '[]' > "$T/no_functions.json"
run "7. no function definitions" --functions_definition "$T/no_functions.json"

echo '[{"name": "fn_a", "parameters": {}, "returns": {"type": "number"}}]' \
    > "$T/no_description.json"
run "8. function without description" \
    --functions_definition "$T/no_description.json"

echo '[{"name": "fn_a", "description": "x", "parameters": 5,
       "returns": {"type": "number"}}]' > "$T/bad_params.json"
run "9. parameters is not an object" \
    --functions_definition "$T/bad_params.json"

# --- prompts: wrong entries / empty -------------------------------------
echo '[{"text": "Greet john"}]' > "$T/bad_prompt.json"
run "10. prompt entry without \"prompt\" key" --input "$T/bad_prompt.json"

echo '[]' > "$T/no_prompts.json"
run "11. empty prompt list (should write [])" \
    --input "$T/no_prompts.json" --output "$T/out_empty.json"
cat "$T/out_empty.json"; echo

# --- output ---------------------------------------------------------------
run "12. output folder is created" \
    --input "$T/no_prompts.json" --output "$T/new/folder/out.json"
ls "$T/new/folder/"

run "13. output path cannot be written" \
    --input "$T/no_prompts.json" --output /proc/nope/out.json

# --- edge-case prompts (these load the model, so they are slower) --------
cat > "$T/edge.json" << 'EOF'
[
  {"prompt": ""},
  {"prompt": "What is the sum of 123456789 and 987654321?"},
  {"prompt": "Greet 'Jean-Luc O\\'Neil'"},
  {"prompt": "Reverse the string 'a\\\\b\\\\c'"},
  {"prompt": "What is the weather in Lisbon?"},
  {"prompt": "Do something with 5"}
]
EOF
run "14. edge cases: empty, large numbers, special chars, no match" \
    --input "$T/edge.json" --output "$T/out_edge.json"
cat "$T/out_edge.json"; echo
uv run python -c "import json; json.load(open('$T/out_edge.json')); print('output is valid JSON')"
