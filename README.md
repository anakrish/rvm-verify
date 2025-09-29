# rvm-verify
Formal Verification of RVM and Policies

## Hitting specific policy locations

The `rvm_to_z3_real.py` driver can force the solver to explore a particular
source location inside a policy. Pass one or more `--hit-span` flags when
running the converter:

```bash
python3 rvm_to_z3_real.py tests/04_multiple_definitions_rvm.json \
	--schema tests/schemas/04_multiple_definitions.json \
	--hit-span tests/policies/04_multiple_definitions.rego:14
```

Each span is written as `path:line` with an optional `:column` suffix (both
1-based). When the solver succeeds, the resulting JSON contains a `hit_spans`
object that records which spans were satisfied.
