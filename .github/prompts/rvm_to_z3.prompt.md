---
mode: agent
---

Goal: Convert Rego Virtual Machine Program to Z3 expressions. Using the python z3 library. Also have ability to convert the in-memory z3 model to
SMT2 format. A key goal is to generate test inputs from the model in json format.

Key concepts in RVM:
- Instructions: Basic operations like loading values, arithmetic operations, comparisons, jumps, etc.
- There is a literal table that holds simple literals (strings, numbers, booleans) as well as complex literals (arrays, objects) with arbitrary nesting.
- Each rule has a register window of max 256 registers. The register 0 is special and holds the final result of the rule evaluation.
- The CallRule instruction is used to invoke other rules. It carefully manages the register window to ensure that each rule has its own isolated set of registers.
- Each rule may have multiple definitions. Each definition corresponds to a rego definition of the rule. Each definition may also have multiple bodies.
Each body is equivalent of a Rego "else" block.
- Rules are of 3 types:
   Complete - Each definition produces a value or undefined. All the definitions must agree on the value.
   PartialSet- Each definition adds value to a set. The final value is the union of all the values.
   PartialObject - Each definition adds a key-value pair to an object. The final value is the combination of all key-value pairs.
- Additionally there are function rules, which have parameters.
  Parameters appear from registers 1 to n, where n is the number of parameters. 0 still is the result register.
- Register naming
  - The fallback strategy is to use a combination of rule name, definition index and register index to make a unique name.
  - Ideally, we want to look into the span info and the source contents from the program to get a better name. The program may optionally store the span information for each instruction. The Program also stores a table of original policy source file contents which the span info indexes into.
  - For assignments, we can look at the source code to figure out a better name for the destination register. Similarly for loop vars etc better names can be inferred.

- There are two kinds of loops
  Foreach - iterates over all elements of a collection (array, set or object)
  It is Ok for some iterations to fail. The loop continues until all elements are processed.
  Every - iterates over all elements of a collection (array, set or object)
  All iterations must succeed. If any iteration fails, the entire loop fails.
  See LoopStart and LoopNext instructions.

- There are also comprehensions, marked by ComprehensionBegin and ComprehensionEnd instruction.
  ComprehensionStart determines whether the comprehension is for an array, set or object. ComprehensionYield adds an element to the comprehension result. 
- It may be necessary to maintain a loop stack, comprehension stack, rule stack to properly handle the semantics. See how vm.rs does it.
- There is also an AssertCondition instruction which
   - if within a rule, causes the rule's current body to fail if the condition is false or undefined.
   - if within a loop, causes the current iteration to fail if the condition is false or undefined. The type of loop (Every or Foreach) determines whether the entire loop fails or just the iteration.

- The RVM operators on a regorus::Value which will be modeled in regorus_value_base.smt2, including all the basic operations like equality, ordering, arithmetic, set operations, object operations etc.


- In Rego, a rule body, comprehension body etc are a sequence of statements,
  semantically joined by AND. For the body (aka query) to succeed, all statements must succeed.

- Some instructions like loops, comprehensions, calls etc have additional parameters stored in separate tables. These need to be handled.

- There are also special instructions LoadInput, LoadData, which load the input and data documents respectively. These need to be tracked to see where input and data are accessed.

- We don't need to model the entire dataflow of RVM. We want to let z3 do as much of the work as possible.

- For instruction handling, we need a dispatcher to dispatch to _handle_<instruction> methods.


Note that, we don't need to model loops and other constructs exactly as they are in RVM. RVM is optimized for execution speed. We can model the semantics more directly in Z3.

Note that we won't know at conversion time whether a register is a number, string, boolean, array, object or set.


The command:
regorus compile -d policy.rego entrypoint -s json -o policy.json
is used to generate the RVM program in json format from Rego source code.

Use rego v1.

Span-directed solving
- The converter supports `--hit-span path:line[:column]` arguments. Each span is 1-based.
- During translation, every targeted span generates a guard that must hold; the solver only returns models that visit those locations.
- Solver output in `*_result.json` includes a `hit_spans` map that records which requested spans were satisfied.


Fuel/height
  * Replace the current object encoding that relies on `object_size`, `object_key`, and `object_value` helpers with a fuel/height-based recursive layout.
  * Declare new recursive datatypes before `Value`:
    - `KeyList ::= KeyNil | KeyCons(key: String, tail: KeyList)`
    - `KeyMap  ::= MapNil | MapCons(key: String, val: Value, tail: KeyMap)`
  * Extend the `Object` constructor in the `Value` ADT to carry `(fuel: Int, keys: KeyList, entries: KeyMap)` instead of the size field.
  * Introduce `keylist_height`, `keymap_height`, and `value_height` recursive functions. Assert that heights strictly decrease down each tail and that every object’s fuel is greater than the height of its key map.
  * Define `object_has_key`, `object_get`, and `value_equal` as recursive functions that consume fuel. Base case: return `false`/`Undefined` when fuel is exhausted; recursive case: inspect the head element and tail-call with `fuel - 1`.
  * Update literal/object construction helpers to build `KeyList`/`KeyMap`, allocate a fresh fuel symbol (e.g., `len + 1`), and add constraints tying fuel to structure length.
  * Remove all positional unrolling over `MAX_OBJECT_FIELDS`; drop `object_size`, `object_key`, and `object_value` function declarations and their uses.
  * Adjust schema constraints and extractors to iterate over the new recursive structure instead of index-based accessors. Ensure result reconstruction respects the new constructors.
  * Regenerate `tmp/*.smt2` fixtures to verify the SMT no longer includes enumerated `object_key obj i` clauses and that Z3 returns quickly on the basic tests.

## Guard/Entrypoint Update Plan (2025-09-30)

- **Typed guard handling**
  - Stop asserting each branch guard (and their disjunction) inside `_execute_rule_typed`; only use guards for span tracking and result multiplexing.
  - Retain per-branch guard expressions so spans keep the full condition, and compute an `any_branch_taken` expression to record in `_rule_branch_activity` for parity with the legacy path.

- **Entrypoint requirement flow**
  - Let `_apply_entrypoint_requirement` handle both pipelines: feed it the typed entrypoint expression and the recorded branch-activity flags instead of unconditional success assertions.
  - Change the default requirement to unconstrained (`any`), and make `--require-success` / `--require-failure` opt-in toggles.
  - Ensure `_ensure_global_constraints` calls `_apply_entrypoint_requirement` exactly once regardless of mode.

- **Fallback semantics**
  - Keep the existing "false on miss" fallback for boolean rules, but rely on the new branch-activity expression for all other rule kinds instead of asserting guard success globally.
  - Initialize/reset `_rule_branch_activity` for both pipelines so entrypoint success/failure constraints remain well-defined.


## Schema-Guided Model Hinting (2025-10-01)

- **Custom JSON Schema extensions**
  - Allow vendor-prefixed keywords (for example, `"x-z3"`) that carry solver hints without breaking Draft-07 compatibility.
  - Support fields such as `template`, `start`, and `padding` for counter-based string generation, plus `preferredValues` to seed soft constraints.
  - Pair hints with standard annotations (`examples`, `default`) so tooling without hint support still has reasonable documentation.

- **Converter integration**
  - When `_build_schema_constraints_typed` encounters hint metadata, emit hard constraints (regex, length) and introduce integer witnesses for templated strings (`name = Concat(prefix, IntToStr(idx))`).
  - Register soft objectives (`assert-soft`) when `preferredValues` are present, ensuring the solver gravitates toward meaningful literals while preserving satisfiability.
  - Maintain per-path counters (e.g., `portCounter`) so repeated elements receive distinct names consistent with the template.

- **Fallback heuristics**
  - Retain minimal defaults (like `Length >= 1`) even without hints to avoid empty-string artifacts.
  - During extraction, if the model leaves a symbol unconstrained, consult the same hint block to synthesize a human-friendly value (using `fallback` or templates).

- **Operational guidance**
  - Document the hint vocabulary and encourage schema authors to localize domain-specific naming rules there rather than baking them into converter logic.
  - Keep a small, shared library of hint handlers so additional schemas can opt in incrementally without touching core solver code.
