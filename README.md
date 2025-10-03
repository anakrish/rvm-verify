# rvm-verify

Typed conversion pipeline for Rego Virtual Machine (RVM) programs. The Python
driver `rvm_to_z3_real.py` translates compiled RVM JSON into Z3 constraints,
solves them, and writes a JSON summary of the model.

## Environment setup

All commands below assume macOS or Linux. Adapt the activation command if
you are using Windows PowerShell.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install z3-solver
```

The converter only depends on the standard library plus `z3-solver`. If you
already have a project-wide dependency spec, install it before running the
commands below.

## Running each test conversion

Every command follows the same pattern:

```bash
python3 rvm_to_z3_real.py <rvm_program.json> <schema.json> -o tmp/<prefix>
```

The `-o tmp/<prefix>` flag selects the output prefix. After each run you will
find:

- `tmp/<prefix>_result.json` – structured summary of the solver result
- `tmp/<prefix>.smt2` – (optional) dumped Z3 problem for debugging

Use the commands below to regenerate all bundled tests. You can compare the
first three runs against the JSON snapshots in `tests/expected/`.

### 01_basic_literal

```bash
python3 rvm_to_z3_real.py \
	tests/01_basic_literal_rvm.json \
	tests/schemas/01_basic_literal.json \
	-o tmp/01_basic_literal
```

Expected output: `tmp/01_basic_literal_result.json` (compare with
`tests/expected/01_basic_literal.json`).

### 02_input_access

```bash
python3 rvm_to_z3_real.py \
	tests/02_input_access_rvm.json \
	tests/schemas/02_input_access.json \
	-o tmp/02_input_access
```

Expected output: `tmp/02_input_access_result.json`
(`tests/expected/02_input_access.json`).

### 03_arithmetic

```bash
python3 rvm_to_z3_real.py \
	tests/03_arithmetic_rvm.json \
	tests/schemas/03_arithmetic.json \
	-o tmp/03_arithmetic
```

Expected output: `tmp/03_arithmetic_result.json`
(`tests/expected/03_arithmetic.json`).

### 04_multiple_definitions

```bash
python3 rvm_to_z3_real.py \
	tests/04_multiple_definitions_rvm.json \
	tests/schemas/04_multiple_definitions.json \
	-o tmp/04_multiple_definitions
```

To force the solver to explore particular rule bodies, add one or more
`--cover` flags that reference the corresponding Rego source lines. You can
group several lines in a single flag or repeat the flag to monitor distinct
spans:

```bash
python3 rvm_to_z3_real.py \
	tests/04_multiple_definitions_rvm.json \
	tests/schemas/04_multiple_definitions.json \
	-o tmp/04_multiple_definitions_cover \
	--cover "tests/policies/04_multiple_definitions.rego:10,15,20" \
	--cover "tests/policies/04_multiple_definitions.rego:25"
```

The reported `coverage` block in `tmp/04_multiple_definitions_cover_result.json`
will include a boolean entry for each requested span.

### allowed_server

```bash
python3 rvm_to_z3_real.py \
	tests/allowed_server_rvm.json \
	tests/schemas/allowed_server.json \
	-o tmp/allowed_server
```

Use `--require-success` if you need the entrypoint to evaluate to `true`.

### compare

```bash
python3 rvm_to_z3_real.py \
	tests/compare_rvm.json \
	tests/schemas/compare.json \
	-o tmp/compare
```

## Understanding the result JSON

Each `*_result.json` file contains the following keys:

| Field | Description |
| --- | --- |
| `status` | `"satisfiable"`, `"unsatisfiable"`, or `"unknown"` based on the Z3 check. |
| `entrypoint_result` | The evaluated value of the entry rule (often a boolean). |
| `input` | Concrete input document synthesized by the solver; respects the accompanying schema. |
| `model_size` | Number of symbols in the returned Z3 model – helps gauge complexity. |
| `coverage` | Map of requested `--cover` / `--hit-span` locations to boolean outcomes (empty if none supplied). |

When the solver fails (`unsatisfiable`), the `entrypoint_result` and `input`
fields are `null`. In the satisfiable case you can feed the synthesized
`input` back into Rego to replay the witness scenario.
