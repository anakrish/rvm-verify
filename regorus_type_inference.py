"""Static type inference for regorus RVM programs.

This module analyses the RVM instruction stream emitted by the regorus
compiler and derives concrete regorus types for every register in each
rule definition.  The inference engine is designed to run before Z3
emission so that the solver never sees the generic ``Value`` algebraic
datatype – instead, subsequent stages can specialise the encoding based
on the concrete types reported here.

The implementation currently focuses on the core instruction subset used
by the existing progressive tests.  The design intentionally keeps the
public API small so that additional instructions and specialisations can
be added incrementally without disturbing callers:

``TypeInferenceEngine``
    Entry point that drives branch-by-branch propagation, memoises rule
    results, and exposes convenience helpers for full-program inference.
``RuleInferenceResult``
    Immutable snapshot of the register type map for a particular rule
    specialisation.  (Specialisation parameters are wired up but not yet
    populated – forthcoming work will track argument types per call
    site.)

Future enhancements will extend the instruction coverage, implement rule
specialisation keyed by parameter types, and integrate the inferred types
into the Z3 emitter.  The engine is nevertheless useful on its own –
unit tests already exercise literal handling and schema-guided object
access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union, Set, TYPE_CHECKING

from regorus_types import (
    ArrayType,
    BOOL_TYPE,
    NULL_TYPE,
    NUMBER_TYPE,
    NumberLiteral,
    ObjectField,
    ObjectType,
    PrimitiveKind,
    PrimitiveType,
    RegorusType,
    SetType,
    STRING_TYPE,
    TypeInferenceError,
    UNKNOWN,
    UnionType,
    UNDEFINED_TYPE,
    literal_type,
)

if TYPE_CHECKING:  # pragma: no cover - imported for type checking only
    from rvm_to_z3_real import RVMInstruction, RVMProgram, RVMRule


@dataclass(frozen=True)
class RuleSignature:
    """Identifier for a rule specialisation.

    ``param_types`` is currently always empty – the infrastructure is in
    place so that future changes can memoise per call-site signatures.
    """

    rule_index: int
    param_types: Tuple[RegorusType, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RuleInferenceResult:
    """Stores the register type map for a rule specialisation."""

    rule_index: int
    rule_name: str
    signature: RuleSignature
    register_types: Mapping[int, RegorusType]

    def type_of(self, register: int) -> RegorusType:
        """Return the inferred type of ``register`` (or ``UNKNOWN``)."""

        return self.register_types.get(register, UNKNOWN)


@dataclass
class RegisterTypeState:
    """Mutable type environment for a single rule branch."""

    rule_name: str
    branch_index: int
    registers: Dict[int, RegorusType] = field(default_factory=dict)
    literal_values: Dict[int, object] = field(default_factory=dict)

    def snapshot(self) -> Dict[int, RegorusType]:
        return dict(self.registers)

    def get(self, register: int) -> RegorusType:
        return self.registers.get(register, UNKNOWN)

    def require(self, register: int) -> RegorusType:
        reg_type = self.get(register)
        if reg_type.is_unknown():
            raise TypeInferenceError(
                f"Register {register} in {self.rule_name} branch {self.branch_index} has unknown type"
            )
        return reg_type

    def set(self, register: int, reg_type: RegorusType) -> None:
        if register in self.registers:
            current = self.registers[register]
            if current is reg_type:
                return
            self.registers[register] = current.join(reg_type)
        else:
            self.registers[register] = reg_type
        if register in self.literal_values and not isinstance(reg_type, (PrimitiveType, NumberLiteral)):
            # Literal cache is only valid for primitive registers.
            del self.literal_values[register]

    def set_literal(self, register: int, value: object, reg_type: RegorusType) -> None:
        self.set(register, reg_type)
        self.literal_values[register] = value

    def move(self, src: int, dest: int) -> None:
        self.set(dest, self.get(src))
        if src in self.literal_values:
            self.literal_values[dest] = self.literal_values[src]
        elif dest in self.literal_values:
            del self.literal_values[dest]

    def forget_literal(self, register: int) -> None:
        self.literal_values.pop(register, None)


class TypeInferenceEngine:
    """Inference driver for regorus RVM programs."""

    def __init__(self, program: "RVMProgram", *, schema: Optional[Mapping[str, object]] = None):
        self.program = program
        self._schema = schema or {}
        self._input_type = schema_to_type(self._schema)
        self._rule_cache: Dict[RuleSignature, RuleInferenceResult] = {}
        self._in_progress: Set[RuleSignature] = set()
        self._comprehension_context: List[Dict[str, object]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def infer_all(self) -> Mapping[str, RuleInferenceResult]:
        """Infer types for every rule in the program."""

        results: Dict[str, RuleInferenceResult] = {}
        for index, rule in enumerate(self.program.rules):
            result = self.infer_rule(index)
            results[rule.name] = result
        return results

    def infer_rule_by_name(self, rule_name: str) -> RuleInferenceResult:
        for index, rule in enumerate(self.program.rules):
            if rule.name == rule_name:
                return self.infer_rule(index)
        raise KeyError(f"Rule not found: {rule_name}")

    def infer_rule(self, rule_index: int, param_types: Optional[Sequence[RegorusType]] = None) -> RuleInferenceResult:
        signature = RuleSignature(rule_index, tuple(param_types or ()))
        if signature in self._rule_cache:
            return self._rule_cache[signature]

        if signature in self._in_progress:
            # Recursion: fall back to unknown result to break the cycle.
            return RuleInferenceResult(
                rule_index=rule_index,
                rule_name=self.program.rules[rule_index].name,
                signature=signature,
                register_types={},
            )

        self._in_progress.add(signature)

        rule = self.program.rules[rule_index]
        branches = self._collect_rule_branches(rule_index)

        branch_results: List[Dict[int, RegorusType]] = []
        for branch_idx, (init_instr, branch_instrs) in enumerate(branches):
            state = RegisterTypeState(rule.name, branch_idx)
            self._apply_rule_init(rule, init_instr, state)
            for instr in branch_instrs:
                self._execute_instruction(rule_index, instr, state)
            branch_results.append(state.snapshot())

        merged = self._merge_branch_results(branch_results)
        result = RuleInferenceResult(rule_index, rule.name, signature, merged)
        self._rule_cache[signature] = result
        self._in_progress.remove(signature)
        return result

    # ------------------------------------------------------------------
    # Branch collection and preprocessing
    # ------------------------------------------------------------------

    def _collect_rule_branches(self, rule_index: int) -> List[Tuple["RVMInstruction", List["RVMInstruction"]]]:
        instructions = self.program.instructions
        branches: List[Tuple["RVMInstruction", List["RVMInstruction"]]] = []

        idx = 0
        total = len(instructions)
        while idx < total:
            instr = instructions[idx]
            if instr.opcode != "RuleInit":
                idx += 1
                continue

            init_instr = instr
            idx += 1
            body: List["RVMInstruction"] = []
            while idx < total and instructions[idx].opcode != "RuleReturn":
                body.append(instructions[idx])
                idx += 1

            if idx < total and instructions[idx].opcode == "RuleReturn":
                # Skip the RuleReturn on the next loop iteration.
                pass

            target_rule_index = init_instr.args[0] if init_instr.args else None
            if target_rule_index == rule_index:
                branches.append((init_instr, body))

            idx += 1

        if not branches:
            raise TypeInferenceError(f"No RuleInit block found for rule index {rule_index}")

        return branches

    def _apply_rule_init(self, rule: "RVMRule", init_instr: "RVMInstruction", state: RegisterTypeState) -> None:
        if not init_instr.args:
            return

        _, result_reg = init_instr.args
        kind = (rule.kind or "").lower()
        if kind == "partialset":
            state.set(result_reg, SetType(UNKNOWN))
        elif kind == "partialobject":
            state.set(result_reg, ObjectType({}))
        else:
            state.set(result_reg, UNKNOWN)

    # ------------------------------------------------------------------
    # Instruction semantics
    # ------------------------------------------------------------------

    def _execute_instruction(self, rule_index: int, instr: "RVMInstruction", state: RegisterTypeState) -> None:
        opcode = instr.opcode
        args = instr.args

        if opcode == "Load":
            literal_idx, dest_reg = args
            value = self._literal_value(literal_idx)
            state.set_literal(dest_reg, value, self._literal_type(literal_idx))
            return

        if opcode == "LoadInput":
            (dest_reg,) = args
            state.set(dest_reg, self._input_type)
            return

        if opcode == "LoadBool":
            dest_reg, bool_value = args
            state.set_literal(dest_reg, bool_value, BOOL_TYPE)
            return

        if opcode == "LoadNull":
            (dest_reg,) = args
            state.set_literal(dest_reg, None, NULL_TYPE)
            return

        if opcode == "LoadUndefined":
            (dest_reg,) = args
            state.set(dest_reg, UNDEFINED_TYPE)
            state.forget_literal(dest_reg)
            return

        if opcode == "Move":
            src_reg, dest_reg = args
            state.move(src_reg, dest_reg)
            return

        if opcode == "IndexLiteral":
            container_reg, literal_idx, dest_reg = args
            literal = self._literal_value(literal_idx)
            result_type = self._index_with_literal(state.get(container_reg), literal)
            state.set(dest_reg, result_type)
            return

        if opcode == "ChainedIndex":
            (params_index,) = args
            result_type = self._execute_chained_index(state, params_index)
            params = self.program.chained_index_params[params_index]
            state.set(params['dest'], result_type)
            return

        if opcode == "Eq":
            left_reg, right_reg, dest_reg = args
            self._ensure_comparable(state.get(left_reg), state.get(right_reg))
            state.set(dest_reg, BOOL_TYPE)
            state.forget_literal(dest_reg)
            return

        if opcode in {"Add", "Sub", "Mul", "Div", "Mod"}:
            left_reg, right_reg, dest_reg = args
            result_type = self._binary_numeric(state.get(left_reg), state.get(right_reg))
            state.set(dest_reg, result_type)
            state.forget_literal(dest_reg)
            return

        if opcode in {"GreaterThan", "LessThan", "GreaterThanOrEqual", "LessThanOrEqual", "Gt", "Ge", "Lt", "Le"}:
            left_reg, right_reg, dest_reg = args
            self._ensure_numeric(state.get(left_reg))
            self._ensure_numeric(state.get(right_reg))
            state.set(dest_reg, BOOL_TYPE)
            state.forget_literal(dest_reg)
            return

        if opcode in {"And", "Or"}:
            left_reg, right_reg, dest_reg = args
            self._ensure_boolean(state.get(left_reg))
            self._ensure_boolean(state.get(right_reg))
            state.set(dest_reg, BOOL_TYPE)
            state.forget_literal(dest_reg)
            return

        if opcode == "Not":
            src_reg, dest_reg = args
            self._ensure_boolean(state.get(src_reg))
            state.set(dest_reg, BOOL_TYPE)
            state.forget_literal(dest_reg)
            return

        if opcode == "ArrayGet":
            array_reg, index_reg, dest_reg = args
            index_type = state.get(index_reg)
            if not self._is_numeric(index_type):
                raise TypeInferenceError("Array index must be numeric")
            result_type = self._array_element(state.get(array_reg))
            state.set(dest_reg, result_type)
            state.forget_literal(dest_reg)
            return

        if opcode == "ArrayLength":
            array_reg, _, dest_reg = args
            self._ensure_array(state.get(array_reg))
            state.set(dest_reg, NumberLiteral((0.0, None)))
            state.forget_literal(dest_reg)
            return

        if opcode == "ObjectGet":
            obj_reg, key_reg, dest_reg = args
            key_type = state.get(key_reg)
            if isinstance(key_type, PrimitiveType) and key_type.kind is PrimitiveKind.STRING:
                # Without a literal key we fall back to additional properties.
                field_type = self._object_dynamic_lookup(state.get(obj_reg))
            else:
                raise TypeInferenceError("Dynamic ObjectGet keys are not yet supported")
            state.set(dest_reg, field_type)
            state.forget_literal(dest_reg)
            return

        if opcode == "ObjectHasKey":
            obj_reg, key_reg, dest_reg = args
            self._ensure_object(state.get(obj_reg))
            key_type = state.get(key_reg)
            if not isinstance(key_type, PrimitiveType) or key_type.kind is not PrimitiveKind.STRING:
                raise TypeInferenceError("ObjectHasKey expects a string key")
            state.set(dest_reg, BOOL_TYPE)
            return

        if opcode == "SetContains":
            set_reg, value_reg, dest_reg = args
            set_type = state.get(set_reg)
            element_type = self._ensure_set(set_type)
            candidate = state.get(value_reg)
            # Ensure compatibility without specialising further.
            if not self._types_overlap(element_type, candidate):
                raise TypeInferenceError("Set membership check compares incompatible types")
            state.set(dest_reg, BOOL_TYPE)
            state.forget_literal(dest_reg)
            return

        if opcode == "ObjectCreate":
            (params_index,) = args
            obj_type = self._execute_object_create(state, params_index)
            params = self.program.object_create_params[params_index]
            state.set(params['dest'], obj_type)
            state.forget_literal(params['dest'])
            return

        if opcode == "SetAdd":
            set_reg, value_reg = args
            element_type = state.get(value_reg)
            current = state.get(set_reg)
            if isinstance(current, SetType):
                joined = current.element_type.join(element_type)
                state.set(set_reg, SetType(joined, current.size_range))
            else:
                state.set(set_reg, SetType(element_type))
            state.forget_literal(set_reg)
            return

        if opcode == "SetCreate":
            (params_index,) = args
            params = self.program.set_create_params[params_index]
            dest_reg = params["dest"]
            element_regs = params.get("elements", []) or []
            element_type: RegorusType = UNKNOWN
            for reg_index in element_regs:
                candidate = state.get(reg_index)
                element_type = candidate if element_type is UNKNOWN else element_type.join(candidate)
            size = len(element_regs)
            size_range = (size, size)
            state.set(dest_reg, SetType(element_type, size_range))
            state.forget_literal(dest_reg)
            return

        if opcode == "BuiltinCall":
            (params_index,) = args
            params = self.program.builtin_call_params[params_index]
            dest_reg = params["dest"]
            builtin_index = params.get("builtin_index", -1)
            num_args = params.get("num_args", 0)
            arg_regs = params.get("args", []) or []
            if 0 <= builtin_index < len(self.program.builtin_info_table):
                builtin_info = self.program.builtin_info_table[builtin_index]
                builtin_name = builtin_info.get("name")
            else:
                raise TypeInferenceError(f"Unknown builtin index {builtin_index}")

            if builtin_name == "count":
                effective_args = arg_regs[:num_args] if num_args else arg_regs
                for reg_index in effective_args:
                    self._ensure_countable(state.get(reg_index))
                state.set(dest_reg, NUMBER_TYPE)
                state.forget_literal(dest_reg)
                return

            raise TypeInferenceError(f"Unsupported builtin for type inference: {builtin_name}")

        if opcode == "ObjectSet":
            obj_reg, key_reg, value_reg = args
            obj_type = self._ensure_object(state.get(obj_reg))
            key_literal = self._literal_from_register(state, key_reg)
            value_type = state.get(value_reg)
            field = obj_type.fields.get(key_literal)
            if field:
                updated_field = field.join(ObjectField(value_type, field.required))
            else:
                updated_field = ObjectField(value_type, required=False)
            new_fields = dict(obj_type.fields)
            new_fields[key_literal] = updated_field
            state.set(obj_reg, ObjectType(new_fields, obj_type.additional))
            state.forget_literal(obj_reg)
            return

        if opcode == "CallRule":
            callee_index, dest_reg = args
            callee_result = self.infer_rule(callee_index)
            state.set(dest_reg, callee_result.type_of(0))
            state.forget_literal(dest_reg)
            return

        if opcode == "LoopStart":
            (params_index,) = args
            params = self.program.loop_params[params_index]
            collection_reg = params.get("collection")
            value_reg = params.get("value_reg")
            key_reg = params.get("key_reg")
            collection_type = state.get(collection_reg) if collection_reg is not None else UNKNOWN
            element_type = self._iterable_element_type(collection_type)
            if value_reg is not None:
                state.set(value_reg, element_type)
                state.forget_literal(value_reg)
            if key_reg is not None:
                key_type = self._iterable_key_type(collection_type)
                state.set(key_reg, key_type)
                state.forget_literal(key_reg)
            return

        if opcode == "ComprehensionBegin":
            (params_index,) = args
            params = self.program.comprehension_begin_params[params_index]
            collection_reg = params.get("collection_reg")
            mode = params.get("mode", "Set")
            value_reg = params.get("value_reg")
            context = {
                "collection_reg": collection_reg,
                "mode": mode,
                "value_reg": value_reg,
                "element_type": UNKNOWN,
            }
            if mode == "Set":
                state.set(collection_reg, SetType(UNKNOWN, (0, None)))
            elif mode == "Array":
                state.set(collection_reg, ArrayType(UNKNOWN, (0, None)))
            else:
                state.set(collection_reg, UNKNOWN)
            state.forget_literal(collection_reg)
            self._comprehension_context.append(context)
            return

        if opcode == "ComprehensionYield":
            if not self._comprehension_context:
                return
            context = self._comprehension_context[-1]
            value_reg = context["value_reg"]
            collection_reg = context["collection_reg"]
            mode = context["mode"]
            value_type = state.get(value_reg) if value_reg is not None else UNKNOWN
            element_type = context["element_type"]
            new_element = value_type if element_type is UNKNOWN else element_type.join(value_type)
            context["element_type"] = new_element
            if mode == "Set":
                state.set(collection_reg, SetType(new_element, (0, None)))
            elif mode == "Array":
                state.set(collection_reg, ArrayType(new_element, (0, None)))
            state.forget_literal(collection_reg)
            return

        if opcode == "ComprehensionEnd":
            if not self._comprehension_context:
                return
            context = self._comprehension_context.pop()
            collection_reg = context["collection_reg"]
            mode = context["mode"]
            element_type = context["element_type"]
            if mode == "Set":
                state.set(collection_reg, SetType(element_type, (0, None)))
            elif mode == "Array":
                state.set(collection_reg, ArrayType(element_type, (0, None)))
            state.forget_literal(collection_reg)
            return

        if opcode in {"Assert", "AssertCondition"}:
            (src_reg,) = args
            self._ensure_boolean(state.get(src_reg))
            return

        if opcode in {"Return", "RuleReturn", "LoopNext", "LoopEnd"}:
            # No direct impact on register types (handled elsewhere or unsupported yet).
            return

        raise TypeInferenceError(f"Unsupported opcode for type inference: {opcode}")

    # ------------------------------------------------------------------
    # Helpers for instruction semantics
    # ------------------------------------------------------------------

    def _execute_chained_index(self, state: RegisterTypeState, params_index: int) -> RegorusType:
        params = self.program.chained_index_params[params_index]
        current_type = state.get(params['root'])
        for component in params['path_components']:
            if 'Literal' in component:
                literal_value = self._literal_value(component['Literal'])
                current_type = self._index_with_literal(current_type, literal_value)
            else:
                register_index = component.get('Register')
                key_type = state.get(register_index) if register_index is not None else UNKNOWN
                current_type = self._index_with_register(current_type, key_type)
        return current_type

    def _execute_object_create(self, state: RegisterTypeState, params_index: int) -> ObjectType:
        params = self.program.object_create_params[params_index]
        fields: Dict[str, ObjectField] = {}

        for entry in params.get('literal_key_fields', []) or []:
            literal_idx, value_reg = entry
            key_literal = self._literal_value(literal_idx)
            if not isinstance(key_literal, str):
                raise TypeInferenceError("ObjectCreate literal keys must be strings")
            value_type = state.get(value_reg)
            fields[str(key_literal)] = ObjectField(value_type, required=True)

        for entry in params.get('fields', []) or []:
            key_reg, value_reg = entry
            key_literal = self._literal_from_register(state, key_reg)
            value_type = state.get(value_reg)
            fields[key_literal] = ObjectField(value_type, required=False)

        template_idx = params.get('template_literal_idx')
        if template_idx is not None:
            template_value = self._literal_value(template_idx)
            template_type = literal_type(template_value)
            template_obj = self._ensure_object(template_type)
            for key, field in template_obj.fields.items():
                fields.setdefault(key, field)

        return ObjectType(fields)

    def _index_with_literal(self, container_type: RegorusType, literal: object) -> RegorusType:
        if isinstance(container_type, ObjectType):
            key = str(literal)
            field = container_type.fields.get(key)
            if field:
                return field.type
            if container_type.additional:
                return container_type.additional
            raise TypeInferenceError(f"Object does not define field '{key}'")

        if isinstance(container_type, ArrayType):
            self._ensure_numeric(literal_type(literal))
            return container_type.element_type

        if isinstance(container_type, UnionType):
            member_results = [self._index_with_literal(member, literal) for member in container_type.members]
            return UnionType.from_members(member_results)

        if container_type.is_unknown():
            return UNKNOWN

        raise TypeInferenceError(f"Cannot index into type {container_type}")

    def _index_with_register(self, container_type: RegorusType, key_type: RegorusType) -> RegorusType:
        if key_type is None:
            key_type = UNKNOWN

        if isinstance(container_type, ObjectType):
            if not self._is_string(key_type):
                raise TypeInferenceError("Dynamic object key must be a string")
            if container_type.additional and not container_type.additional.is_unknown():
                return container_type.additional
            candidate_fields = [
                field.type
                for field in container_type.fields.values()
                if field.type is not UNKNOWN
            ]
            if candidate_fields:
                return UnionType.from_members(tuple(candidate_fields))
            return UNKNOWN

        if isinstance(container_type, ArrayType):
            if not key_type.is_unknown():
                self._ensure_numeric(key_type)
            return container_type.element_type

        if isinstance(container_type, SetType):
            return container_type.element_type

        if isinstance(container_type, UnionType):
            member_results = [
                self._index_with_register(member, key_type)
                for member in container_type.members
            ]
            return UnionType.from_members(tuple(member_results))

        if container_type.is_unknown():
            return UNKNOWN

        return UNKNOWN

    def _array_element(self, array_type: RegorusType) -> RegorusType:
        if isinstance(array_type, ArrayType):
            return array_type.element_type
        if isinstance(array_type, UnionType):
            return UnionType.from_members(self._array_element(member) for member in array_type.members)
        if array_type.is_unknown():
            return UNKNOWN
        raise TypeInferenceError("Expected array type")

    def _object_dynamic_lookup(self, obj_type: RegorusType) -> RegorusType:
        if isinstance(obj_type, ObjectType):
            if obj_type.additional:
                return obj_type.additional
            raise TypeInferenceError("Object does not allow additional properties")
        if isinstance(obj_type, UnionType):
            return UnionType.from_members(self._object_dynamic_lookup(member) for member in obj_type.members)
        if obj_type.is_unknown():
            return UNKNOWN
        raise TypeInferenceError("Expected object type for dynamic lookup")

    def _binary_numeric(self, left: RegorusType, right: RegorusType) -> RegorusType:
        self._ensure_numeric(left)
        self._ensure_numeric(right)
        if isinstance(left, NumberLiteral) and isinstance(right, NumberLiteral):
            low1, high1 = left.value or (None, None)
            low2, high2 = right.value or (None, None)
            if low1 is not None and low2 is not None and high1 is not None and high2 is not None:
                # Interval arithmetic (very conservative)
                return NumberLiteral((None if low1 is None or low2 is None else min(low1, low2), None))
        return NUMBER_TYPE

    def _ensure_numeric(self, value_type: RegorusType) -> None:
        if not self._is_numeric(value_type):
            raise TypeInferenceError(f"Expected numeric type, got {value_type}")

    def _ensure_boolean(self, value_type: RegorusType) -> None:
        if not self._is_boolean(value_type):
            raise TypeInferenceError(f"Expected boolean type, got {value_type}")

    def _ensure_array(self, value_type: RegorusType) -> None:
        if isinstance(value_type, ArrayType):
            return
        if isinstance(value_type, UnionType) and all(isinstance(m, ArrayType) for m in value_type.members):
            return
        if value_type.is_unknown():
            return
        raise TypeInferenceError(f"Expected array type, got {value_type}")

    def _ensure_object(self, value_type: RegorusType) -> ObjectType:
        if isinstance(value_type, ObjectType):
            return value_type
        if isinstance(value_type, UnionType):
            members = [self._ensure_object(member) for member in value_type.members]
            merged = {}
            additional: Optional[RegorusType] = None
            for member in members:
                for key, field in member.fields.items():
                    if key in merged:
                        merged[key] = merged[key].join(field)
                    else:
                        merged[key] = field
                if member.additional:
                    additional = member.additional if additional is None else additional.join(member.additional)
            return ObjectType(merged, additional)
        if value_type.is_unknown():
            return ObjectType({})
        raise TypeInferenceError(f"Expected object type, got {value_type}")

    def _ensure_set(self, value_type: RegorusType) -> RegorusType:
        if isinstance(value_type, SetType):
            return value_type.element_type
        if isinstance(value_type, UnionType):
            members = [self._ensure_set(member) for member in value_type.members]
            return UnionType.from_members(members)
        if value_type.is_unknown():
            return UNKNOWN
        raise TypeInferenceError(f"Expected set type, got {value_type}")

    def _ensure_comparable(self, left: RegorusType, right: RegorusType) -> None:
        if left.is_unknown() or right.is_unknown():
            return
        if self._types_overlap(left, right):
            return
        raise TypeInferenceError(f"Cannot compare incompatible types: {left} vs {right}")

    def _types_overlap(self, left: RegorusType, right: RegorusType) -> bool:
        if left is right:
            return True
        if isinstance(left, UnionType):
            return any(self._types_overlap(member, right) for member in left.members)
        if isinstance(right, UnionType):
            return any(self._types_overlap(left, member) for member in right.members)
        if isinstance(left, PrimitiveType) and isinstance(right, PrimitiveType):
            return left.kind is right.kind
        if isinstance(left, NumberLiteral) and isinstance(right, NumberLiteral):
            return True
        if isinstance(left, NumberLiteral) and self._is_numeric(right):
            return True
        if isinstance(right, NumberLiteral) and self._is_numeric(left):
            return True
        if isinstance(left, (ArrayType, SetType, ObjectType)) and isinstance(right, type(left)):
            return True
        if left.is_unknown() or right.is_unknown():
            return True
        return False

    def _merge_branch_results(self, branches: Sequence[Dict[int, RegorusType]]) -> Dict[int, RegorusType]:
        merged: Dict[int, RegorusType] = {}
        for branch in branches:
            for register, reg_type in branch.items():
                if register in merged:
                    merged[register] = merged[register].join(reg_type)
                else:
                    merged[register] = reg_type
        return merged

    # ------------------------------------------------------------------
    # Literal helpers
    # ------------------------------------------------------------------

    def _literal_value(self, literal_index: int) -> object:
        try:
            return self.program.literals[literal_index]
        except IndexError as exc:  # pragma: no cover - defensive
            raise TypeInferenceError(f"Literal index out of range: {literal_index}") from exc

    @lru_cache(maxsize=None)
    def _literal_type(self, literal_index: int) -> RegorusType:
        return literal_type(self._literal_value(literal_index))

    def _literal_from_register(self, state: RegisterTypeState, register: int) -> str:
        if register in state.literal_values:
            value = state.literal_values[register]
            if isinstance(value, str):
                return value
            raise TypeInferenceError("Expected string literal in register")
        raise TypeInferenceError("Register does not contain a tracked literal value")

    # ------------------------------------------------------------------
    # Primitive predicates
    # ------------------------------------------------------------------

    @staticmethod
    def _is_numeric(value_type: RegorusType) -> bool:
        if isinstance(value_type, PrimitiveType) and value_type.kind is PrimitiveKind.NUMBER:
            return True
        if isinstance(value_type, NumberLiteral):
            return True
        if isinstance(value_type, UnionType):
            return all(TypeInferenceEngine._is_numeric(member) for member in value_type.members)
        if value_type.is_unknown():
            return True
        return False

    @staticmethod
    def _is_string(value_type: RegorusType) -> bool:
        if isinstance(value_type, PrimitiveType) and value_type.kind is PrimitiveKind.STRING:
            return True
        if isinstance(value_type, UnionType):
            return all(TypeInferenceEngine._is_string(member) for member in value_type.members)
        if value_type.is_unknown():
            return True
        return False

    @staticmethod
    def _is_boolean(value_type: RegorusType) -> bool:
        if isinstance(value_type, PrimitiveType) and value_type.kind is PrimitiveKind.BOOL:
            return True
        if isinstance(value_type, UnionType):
            return all(TypeInferenceEngine._is_boolean(member) for member in value_type.members)
        if value_type.is_unknown():
            return True
        return False

    def _iterable_element_type(self, collection_type: RegorusType) -> RegorusType:
        if isinstance(collection_type, ArrayType):
            return collection_type.element_type
        if isinstance(collection_type, SetType):
            return collection_type.element_type
        if isinstance(collection_type, ObjectType):
            member_types = [field.type for field in collection_type.fields.values()]
            if collection_type.additional:
                member_types.append(collection_type.additional)
            if not member_types:
                return UNKNOWN
            return UnionType.from_members(tuple(member_types)) if len(member_types) > 1 else member_types[0]
        if isinstance(collection_type, UnionType):
            members = [self._iterable_element_type(member) for member in collection_type.members]
            return UnionType.from_members(tuple(members)) if len(members) > 1 else members[0]
        if collection_type.is_unknown():
            return UNKNOWN
        raise TypeInferenceError(f"Cannot iterate over type {collection_type}")

    def _iterable_key_type(self, collection_type: RegorusType) -> RegorusType:
        if isinstance(collection_type, ArrayType):
            return NUMBER_TYPE
        if isinstance(collection_type, SetType):
            return UNKNOWN
        if isinstance(collection_type, ObjectType):
            return STRING_TYPE
        if isinstance(collection_type, UnionType):
            members = [self._iterable_key_type(member) for member in collection_type.members]
            return UnionType.from_members(tuple(members)) if len(members) > 1 else members[0]
        if collection_type.is_unknown():
            return UNKNOWN
        return UNKNOWN

    def _ensure_countable(self, value_type: RegorusType) -> None:
        if isinstance(value_type, (ArrayType, SetType, ObjectType)):
            return
        if isinstance(value_type, PrimitiveType) and value_type.kind is PrimitiveKind.STRING:
            return
        if isinstance(value_type, UnionType):
            for member in value_type.members:
                self._ensure_countable(member)
            return
        if value_type.is_unknown():
            return
        raise TypeInferenceError(f"count expects array, set, object, or string; got {value_type}")


# ----------------------------------------------------------------------
# Schema conversion helpers
# ----------------------------------------------------------------------


def schema_to_type(schema: Mapping[str, object]) -> RegorusType:
    """Convert JSON Schema snippets to regorus types.

    The conversion intentionally focuses on the constructs exercised by
    the sample schemas in ``tests/schemas``.  Unsupported features fall
    back to ``UNKNOWN`` so that callers can still run, albeit with less
    precision.
    """

    if not schema:
        return UNKNOWN

    for key in ("oneOf", "anyOf"):
        if key in schema:
            members = [schema_to_type(option) for option in schema[key]]
            return UnionType.from_members(tuple(members))

    if "allOf" in schema:
        result = UNKNOWN
        for option in schema["allOf"]:
            option_type = schema_to_type(option)
            result = result.join(option_type) if result is not UNKNOWN else option_type
        return result

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        members = [schema_to_type({**schema, "type": t}) for t in schema_type]
        return UnionType.from_members(tuple(members))

    if schema_type == "object":
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        fields: Dict[str, ObjectField] = {}
        for name, subschema in properties.items():
            fields[name] = ObjectField(schema_to_type(subschema), required=name in required)

        additional = schema.get("additionalProperties", None)
        if additional is False:
            additional_type: Optional[RegorusType] = None
        elif additional is True:
            additional_type = UNKNOWN
        elif isinstance(additional, dict):
            additional_type = schema_to_type(additional)
        else:
            additional_type = None
        return ObjectType(fields, additional_type)

    if schema_type == "array":
        items = schema.get("items")
        if isinstance(items, list):
            element_type = UnionType.from_members(tuple(schema_to_type(item) for item in items))
        elif isinstance(items, dict):
            element_type = schema_to_type(items)
        else:
            element_type = UNKNOWN
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        return ArrayType(element_type, (min_items, max_items))

    if schema_type == "string":
        return STRING_TYPE
    if schema_type == "boolean":
        return BOOL_TYPE
    if schema_type in {"number", "integer"}:
        return NUMBER_TYPE
    if schema_type == "null":
        return NULL_TYPE

    return UNKNOWN
