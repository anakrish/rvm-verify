#!/usr/bin/env python3
"""
RVM to Z3 Converter - Real Implementation

Converts Rego Virtual Machine programs (from regorus compiler) to Z3 expressions.
Supports real RVM JSON format and comprehensive instruction handling.

This implementation follows the RVM specification and handles:
- Real RVM JSON program parsing
- Complete instruction set with dispatcher pattern
- Register windows and rule semantics
- Loops, comprehensions, and control flow
- Input/data document tracking
- Z3 constraint generation and model extraction

Usage:
    python3 rvm_to_z3_real.py <rvm_program.json> [schema.json] [output_prefix]
        [--cover path:line[:column]]...
"""

import argparse
import json
import sys
import z3
from collections import defaultdict
from typing import Dict, List, Any, Optional, Union, Set, Tuple, Callable, Iterable, Mapping, Sequence, TYPE_CHECKING
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

# Import existing schema components
try:
    from z3_json_extractor import Z3JsonExtractor
except ImportError:
    print("Warning: Schema components not available")

from regorus_type_inference import TypeInferenceEngine, RuleInferenceResult
from regorus_types import (
    RegorusType,
    PrimitiveType,
    PrimitiveKind,
    NumberLiteral,
    UnionType,
    UNKNOWN,
    ObjectType,
    ObjectField,
    ArrayType,
    SetType,
    literal_type,
)

# ==============================================================================
# RVM Program Data Structures (Real Format)
# ==============================================================================

@dataclass
class RVMInstruction:
    """Real RVM instruction from JSON"""
    opcode: str
    args: List[Any] = field(default_factory=list)
    span: Optional[Dict[str, Any]] = None

@dataclass
class RVMRule:
    """Real RVM rule structure"""
    name: str
    kind: str  # "complete", "partial_set", "partial_object"
    is_function: bool
    num_params: int
    definitions: List[Dict[str, Any]]

@dataclass
class RVMProgram:
    """Real RVM program from regorus compiler"""
    entrypoint: int  # Changed to int as it's instruction index
    rules: List[RVMRule]
    literals: List[Any]
    strings: List[str] = field(default_factory=list)
    source_names: List[str] = field(default_factory=list)
    source_contents: List[str] = field(default_factory=list)
    instructions: List[RVMInstruction] = field(default_factory=list)
    builtin_info_table: List[Dict[str, Any]] = field(default_factory=list)
    
    # Additional tables for complex instructions
    call_sites: List[Dict[str, Any]] = field(default_factory=list)
    loop_info: List[Dict[str, Any]] = field(default_factory=list)
    comprehension_info: List[Dict[str, Any]] = field(default_factory=list)
    chained_index_params: List[Dict[str, Any]] = field(default_factory=list)
    object_create_params: List[Dict[str, Any]] = field(default_factory=list)
    set_create_params: List[Dict[str, Any]] = field(default_factory=list)
    loop_params: List[Dict[str, Any]] = field(default_factory=list)
    comprehension_begin_params: List[Dict[str, Any]] = field(default_factory=list)
    builtin_call_params: List[Dict[str, Any]] = field(default_factory=list)
    loop_params: List[Dict[str, Any]] = field(default_factory=list)
    comprehension_begin_params: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SpanTarget:
    """Represents a user-requested source span to hit."""

    source: str
    line: int
    column: Optional[int] = None

    def key(self) -> str:
        base = f"{self.source}:{self.line}"
        if self.column is not None:
            return f"{base}:{self.column}"
        return base


@dataclass
class TypedObjectValue:
    """Lightweight typed object representation for the typed conversion pipeline."""

    name: str
    fields: Dict[str, Union[z3.ExprRef, 'TypedObjectValue', 'TypedSetValue', 'TypedArrayValue']] = field(default_factory=dict)
    field_types: Dict[str, Optional[RegorusType]] = field(default_factory=dict)
    dynamic_candidates: List['TypedObjectValue'] = field(default_factory=list)
    candidate_source_arrays: List['TypedArrayValue'] = field(default_factory=list)

    def ensure_subobject(
        self,
        key: str,
        builder: Callable[[str], 'TypedObjectValue'],
    ) -> 'TypedObjectValue':
        existing = self.fields.get(key)
        if isinstance(existing, TypedObjectValue):
            return existing
        subobject = builder(key)
        self.fields[key] = subobject
        return subobject

    def get_or_create_field_expr(
        self,
        key: str,
        builder: Callable[[str], z3.ExprRef],
        field_type: Optional[RegorusType] = None,
    ) -> z3.ExprRef:
        existing = self.fields.get(key)
        if isinstance(existing, TypedObjectValue):
            raise TypeError(f"Field '{key}' is already registered as an object")
        if isinstance(existing, TypedSetValue):
            raise TypeError(f"Field '{key}' is already registered as a set")
        if isinstance(existing, TypedArrayValue):
            raise TypeError(f"Field '{key}' is already registered as an array")
        if existing is None:
            existing = builder(key)
            self.fields[key] = existing
        if field_type is not None:
            self.field_types[key] = field_type
        return existing

    def get_or_create_field(
        self,
        key: str,
        builder: Callable[[str], z3.ExprRef],
        field_type: Optional[RegorusType] = None,
    ) -> z3.ExprRef:
        return self.get_or_create_field_expr(key, builder, field_type)

    def ensure_array(
        self,
        key: str,
        builder: Callable[[str], 'TypedArrayValue'],
    ) -> 'TypedArrayValue':
        existing = self.fields.get(key)
        if isinstance(existing, TypedArrayValue):
            return existing
        array_value = builder(key)
        self.fields[key] = array_value
        return array_value

    def set_field_expr(
        self,
        key: str,
        expr: z3.ExprRef,
        field_type: Optional[RegorusType] = None,
    ) -> z3.ExprRef:
        return self.set_field_value(key, expr, field_type)

    def set_field_value(
        self,
        key: str,
        value: Union[z3.ExprRef, 'TypedObjectValue', 'TypedSetValue', 'TypedArrayValue'],
        field_type: Optional[RegorusType] = None,
    ) -> Union[z3.ExprRef, 'TypedObjectValue', 'TypedSetValue', 'TypedArrayValue']:
        self.fields[key] = value
        if field_type is not None:
            self.field_types[key] = field_type
        return value


@dataclass
class TypedArrayValue:
    """Typed array representation used by the typed conversion and schema pipeline."""

    name: str
    element_type: Optional[RegorusType] = None
    length_symbol: Optional[z3.ArithRef] = None
    elements: Dict[int, Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', 'TypedArrayValue']] = field(default_factory=dict)
    symbol: Optional[z3.ExprRef] = None
    dynamic_elements: Dict[str, Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', 'TypedArrayValue']] = field(default_factory=dict)
    dynamic_element_types: Dict[str, Optional[RegorusType]] = field(default_factory=dict)
    dynamic_candidates: List['TypedArrayValue'] = field(default_factory=list)
    parent_object: Optional[TypedObjectValue] = None

    def ensure_length_symbol(self, allocator: Callable[[str], z3.ArithRef]) -> z3.ArithRef:
        if self.length_symbol is None:
            self.length_symbol = allocator(self.name)
        return self.length_symbol

    def ensure_element(
        self,
        index: int,
        builder: Callable[[int], Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', 'TypedArrayValue']],
    ) -> Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', 'TypedArrayValue']:
        existing = self.elements.get(index)
        if existing is not None:
            return existing
        created = builder(index)
        self.elements[index] = created
        return created

    def ensure_dynamic_element(
        self,
        key: str,
        builder: Callable[[str], Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', 'TypedArrayValue']],
        element_type: Optional[RegorusType] = None,
    ) -> Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', 'TypedArrayValue']:
        existing = self.dynamic_elements.get(key)
        if existing is None:
            existing = builder(key)
            self.dynamic_elements[key] = existing
        if element_type is not None:
            self.dynamic_element_types[key] = element_type
        return existing

    def ensure_symbol(self, allocator: Callable[[str], z3.ExprRef]) -> z3.ExprRef:
        if self.symbol is None:
            self.symbol = allocator(self.name)
        return self.symbol


@dataclass
class TypedSetValue:
    """Typed set representation used by the typed conversion pipeline."""

    name: str
    element_type: Optional[RegorusType] = None
    elements: List[Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', TypedArrayValue]] = field(default_factory=list)
    element_guards: List[z3.BoolRef] = field(default_factory=list)
    symbol: Optional[z3.ExprRef] = None
    size_symbol: Optional[z3.ArithRef] = None

    def add_element(
        self,
        value: Union[z3.ExprRef, TypedObjectValue, 'TypedSetValue', TypedArrayValue],
        guard: Optional[z3.BoolRef] = None,
    ) -> None:
        self.elements.append(value)
        if guard is None:
            guard = z3.BoolVal(True)
        self.element_guards.append(guard)

    def ensure_symbol(self, allocator: Callable[[str], z3.ExprRef]) -> z3.ExprRef:
        if self.symbol is None:
            self.symbol = allocator(self.name)
        return self.symbol

    def ensure_size_symbol(self, allocator: Callable[[str], z3.ArithRef]) -> z3.ArithRef:
        if self.size_symbol is None:
            self.size_symbol = allocator(self.name)
        return self.size_symbol


@dataclass(frozen=True)
class CandidateBinding:
    """Represents a concrete candidate backing a dynamic expression."""

    expr: Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue]
    owner: Optional[Union[TypedObjectValue, TypedArrayValue]] = None
    index: Optional[int] = None

# ==============================================================================
# Z3 Value System with regorus::Value Integration
# ==============================================================================

class Z3ValueSystem:
    """Z3 integration using an algebraic data-type for regorus::Value."""

    def __init__(self, key_universe: Optional[Set[str]] = None):
        self.solver = z3.Solver()
        self.solver.set(timeout=20000)
        
        # Store key universe for pattern-based quantifier optimization
        self.key_universe = key_universe if key_universe else set()

        # resource bounds inherited from the previous implementation
        self.MAX_ARRAY_LENGTH = 50
        self.MAX_SET_SIZE = 50
        self.MAX_OBJECT_FIELDS = 15
        self.MAX_NESTING_DEPTH = 4

        self._symbol_counter = 0

        # Define mutually recursive datatypes using proper Z3 API
        KeyListRef = z3.Datatype('KeyList')
        KeyMapRef = z3.Datatype('KeyMap')
        ValueRef = z3.Datatype('Value')
        
        # KeyList definition
        KeyListRef.declare('KeyNil')
        KeyListRef.declare('KeyCons', ('key', z3.StringSort()), ('tail', KeyListRef))
        
        # KeyMap definition
        KeyMapRef.declare('MapNil') 
        KeyMapRef.declare('MapCons', ('key', z3.StringSort()), ('val', ValueRef), ('tail', KeyMapRef))
        
        # Value definition with new Object constructor
        ValueRef.declare('Null')
        ValueRef.declare('Undefined') 
        ValueRef.declare('Bool', ('bool_payload', z3.BoolSort()))
        ValueRef.declare('Number', ('number_payload', z3.RealSort()))
        ValueRef.declare('String', ('string_payload', z3.StringSort()))
        ValueRef.declare('Array', ('array_length', z3.IntSort()))
        ValueRef.declare('Set', ('set_size', z3.IntSort()))
        ValueRef.declare('Object', ('fuel', z3.IntSort()), ('keys', KeyListRef), ('entries', KeyMapRef))
        
        # Create the datatypes
        self.KeyList, self.KeyMap, self.Value = z3.CreateDatatypes(KeyListRef, KeyMapRef, ValueRef)

        # Cached commonly used sorts / constants
        self.undefined_value = self.Value.Undefined
        self.undefined_python = None

        # External functional storage for composite payloads
        self.array_element_func = z3.Function('array_element', self.Value, z3.IntSort(), self.Value)
        self.set_element_func = z3.Function('set_element', self.Value, z3.IntSort(), self.Value)

        # Track allocated object values for post-processing constraints
        self._tracked_objects: List[z3.ExprRef] = []
        self._object_key_hints: Dict[z3.ExprRef, Set[str]] = {}
        self._object_depths: Dict[z3.ExprRef, int] = {}
        self._object_children: Dict[z3.ExprRef, Set[z3.ExprRef]] = {}
        self._object_allowed_keys: Dict[z3.ExprRef, Set[str]] = {}

        self.OBJECT_FUEL_SLACK = 1

        # Height functions for termination
        self.keylist_height = z3.RecFunction('keylist_height', self.KeyList, z3.IntSort())
        self.keymap_height = z3.RecFunction('keymap_height', self.KeyMap, z3.IntSort())
        self.value_height = z3.RecFunction('value_height', self.Value, z3.IntSort())
        
        # Fuel-based recursive helpers with termination guarantees
        self.object_has_key_rec = z3.RecFunction('object_has_key_rec', self.Value, z3.StringSort(), z3.IntSort(), z3.BoolSort())
        self.object_get_rec = z3.RecFunction('object_get_rec', self.Value, z3.StringSort(), z3.IntSort(), self.Value)
        
        # Height axioms for ADT constructors - with more careful constraints
        v_null = z3.Const('v_null', self.Value)
        v_bool = z3.Const('v_bool', self.Value)
        v_num = z3.Const('v_num', self.Value)
        v_str = z3.Const('v_str', self.Value)
        v_arr = z3.Const('v_arr', self.Value)
        v_set = z3.Const('v_set', self.Value)
        v_obj = z3.Const('v_obj', self.Value)
        
        # Define height function but don't add universal axioms that constrain all values
        # This avoids over-constraining for simple policies
        
        # Define height functions
        ks_var = z3.Const('ks', self.KeyList)
        km_var = z3.Const('km', self.KeyMap)
        v_var = z3.Const('v', self.Value)
        
        keylist_height_body = z3.If(self.KeyList.is_KeyNil(ks_var), z3.IntVal(0),
                                   z3.IntVal(1) + self.keylist_height(self.KeyList.tail(ks_var)))
        z3.RecAddDefinition(self.keylist_height, (ks_var,), keylist_height_body)
        
        keymap_height_body = z3.If(self.KeyMap.is_MapNil(km_var), z3.IntVal(0),
                                  z3.IntVal(1) + self.keymap_height(self.KeyMap.tail(km_var)))
        z3.RecAddDefinition(self.keymap_height, (km_var,), keymap_height_body)
        
        value_height_body = z3.If(self.is_null(v_var), z3.IntVal(1),
                           z3.If(self.is_undefined(v_var), z3.IntVal(1),
                           z3.If(self.is_bool(v_var), z3.IntVal(1),
                           z3.If(self.is_number(v_var), z3.IntVal(1),
                           z3.If(self.is_string(v_var), z3.IntVal(1),
                           z3.If(self.is_array(v_var), z3.IntVal(1) + self.array_length(v_var),
                           z3.If(self.is_set(v_var), z3.IntVal(1) + self.set_size(v_var),
                           z3.If(self.is_object(v_var), self.object_fuel(v_var), z3.IntVal(1)))))))))
        z3.RecAddDefinition(self.value_height, (v_var,), value_height_body)
        
        # Helper for keymap lookup - define first since it's used by object helpers
        self._keymap_get = z3.RecFunction('keymap_get', self.KeyMap, z3.StringSort(), z3.IntSort(), self.Value)
        
        def _get_from_keymap_body(keymap: z3.ExprRef, key: z3.SeqRef, fuel: z3.ArithRef) -> z3.ExprRef:
            return z3.If(fuel <= 0, self.undefined_value,
                   z3.If(self.KeyMap.is_MapNil(keymap), self.undefined_value,
                   z3.If(self.KeyMap.key(keymap) == key, self.KeyMap.val(keymap),
                         self._keymap_get(self.KeyMap.tail(keymap), key, fuel - 1))))
        
        km_var2 = z3.Const('km2', self.KeyMap)
        key_var2 = z3.String('key2')
        fuel_var2 = z3.Int('fuel2')
        z3.RecAddDefinition(self._keymap_get, (km_var2, key_var2, fuel_var2), _get_from_keymap_body(km_var2, key_var2, fuel_var2))
        
        # Define fuel-based object helpers
        obj_var = z3.Const('obj_axiom', self.Value)
        key_var = z3.String('key_axiom')
        fuel_var = z3.Int('fuel_axiom')
        
        def _object_has_key_body(obj: z3.ExprRef, key: z3.SeqRef, fuel: z3.ArithRef) -> z3.BoolRef:
            return z3.If(fuel <= 0, z3.BoolVal(False),
                   z3.If(z3.Not(self.is_object(obj)), z3.BoolVal(False),
                   z3.If(self.KeyList.is_KeyNil(self.object_keys(obj)), z3.BoolVal(False),
             z3.If(self.KeyList.key(self.object_keys(obj)) == key,
                 z3.Not(self.is_undefined(self._keymap_get(self.object_entries(obj), key, fuel))),
                         self.object_has_key_rec(self.Value.Object(fuel - 1, 
                                                                  self.KeyList.tail(self.object_keys(obj)),
                                                                  self.object_entries(obj)), key, fuel - 1)))))
        
        def _object_get_body(obj: z3.ExprRef, key: z3.SeqRef, fuel: z3.ArithRef) -> z3.ExprRef:
            return z3.If(fuel <= 0, self.undefined_value,
                   z3.If(z3.Not(self.is_object(obj)), self.undefined_value,
                   z3.If(self.KeyList.is_KeyNil(self.object_keys(obj)), self.undefined_value,
                   z3.If(self.KeyList.key(self.object_keys(obj)) == key,
                         self._keymap_get(self.object_entries(obj), key, fuel),
                         self.object_get_rec(self.Value.Object(fuel - 1,
                                                              self.KeyList.tail(self.object_keys(obj)),
                                                              self.object_entries(obj)), key, fuel - 1)))))
        
        z3.RecAddDefinition(self.object_has_key_rec, (obj_var, key_var, fuel_var), _object_has_key_body(obj_var, key_var, fuel_var))
        z3.RecAddDefinition(self.object_get_rec, (obj_var, key_var, fuel_var), _object_get_body(obj_var, key_var, fuel_var))

        # Recursive structural equality as a Z3 recursive function
        self.value_equal_func = z3.RecFunction('value_equal', self.Value, self.Value, z3.BoolSort())

        left = z3.Const('ve_left', self.Value)
        right = z3.Const('ve_right', self.Value)
        array_idx = z3.Int('ve_array_idx')
        set_elem = z3.Const('ve_set_elem', self.Value)
        obj_key = z3.String('ve_obj_key')

        array_case = z3.And(
            self.array_length(left) == self.array_length(right),
            z3.ForAll([array_idx],
                      z3.Implies(
                          z3.And(array_idx >= 0, array_idx < self.array_length(left)),
                          self.value_equal_func(self.array_get(left, array_idx),
                                                self.array_get(right, array_idx))
                      ))
        )

        def set_contains_expr(container: z3.ExprRef, element: z3.ExprRef) -> z3.BoolRef:
            set_idx = z3.Int('ve_set_idx')
            return z3.Exists([set_idx],
                             z3.And(
                                 set_idx >= 0,
                                 set_idx < self.set_size(container),
                                 self.value_equal_func(self.set_element_func(container, set_idx), element)
                             ))

        # Build object equality case with optional pattern-based optimization
        has_key_left = self.object_has_key(left, obj_key)
        has_key_right = self.object_has_key(right, obj_key)
        get_left = self.object_get(left, obj_key)
        get_right = self.object_get(right, obj_key)

        if self.key_universe:
            key_literals = sorted(self.key_universe)
            key_guard = z3.Or([obj_key == z3.StringVal(k) for k in key_literals]) if key_literals else z3.BoolVal(True)
            patterns_has = [has_key_left, has_key_right]
            patterns_get = [has_key_left, self.value_equal_func(get_left, get_right)]
            forall_has = z3.ForAll(
                [obj_key],
                z3.Implies(key_guard, has_key_left == has_key_right),
                patterns=patterns_has
            )
            forall_values = z3.ForAll(
                [obj_key],
                z3.Implies(z3.And(key_guard, has_key_left),
                           self.value_equal_func(get_left, get_right)),
                patterns=patterns_get
            )
        else:
            key_guard = z3.BoolVal(True)
            forall_has = z3.ForAll([obj_key], has_key_left == has_key_right)
            forall_values = z3.ForAll(
                [obj_key],
                z3.Implies(has_key_left, self.value_equal_func(get_left, get_right))
            )

        object_case = z3.And(
            self.object_fuel(left) == self.object_fuel(right),
            forall_has,
            forall_values
        )

        set_case = z3.And(
            self.set_size(left) == self.set_size(right),
            z3.ForAll([set_elem],
                      set_contains_expr(left, set_elem) == set_contains_expr(right, set_elem))
        )

        value_equal_body = z3.If(self.is_null(left), self.is_null(right),
            z3.If(self.is_undefined(left), self.is_undefined(right),
            z3.If(self.is_bool(left),
                  z3.And(self.is_bool(right), self.get_bool(left) == self.get_bool(right)),
            z3.If(self.is_number(left),
                  z3.And(self.is_number(right), self.get_number(left) == self.get_number(right)),
            z3.If(self.is_string(left),
                  z3.And(self.is_string(right), self.get_string(left) == self.get_string(right)),
            z3.If(self.is_array(left),
                  z3.And(self.is_array(right), array_case),
            z3.If(self.is_set(left),
                  z3.And(self.is_set(right), set_case),
            z3.If(self.is_object(left),
                  z3.And(self.is_object(right), object_case),
                  z3.BoolVal(False))))))))
        )


        
        z3.RecAddDefinition(self.value_equal_func, (left, right), value_equal_body)

    # ------------------------------------------------------------------
    # Fresh symbol helpers
    # ------------------------------------------------------------------
    def _fresh_name(self, prefix: str) -> str:
        self._symbol_counter += 1
        return f"{prefix}_{self._symbol_counter}"

    def _fresh_bool(self, prefix: str = 'bool') -> z3.BoolRef:
        name = self._fresh_name(prefix)
        return z3.Bool(name)

    def _fresh_int(self, prefix: str = 'int') -> z3.ArithRef:
        name = self._fresh_name(prefix)
        return z3.Int(name)

    def _fresh_real(self, prefix: str = 'real') -> z3.ArithRef:
        name = self._fresh_name(prefix)
        return z3.Real(name)

    def _fresh_string(self, prefix: str = 'str') -> z3.SeqRef:
        name = self._fresh_name(prefix)
        return z3.String(name)

    def _set_object_depth(self, obj: z3.ExprRef, depth: int) -> None:
        if depth < 0:
            depth = 0
        previous = self._object_depths.get(obj)
        if previous is not None and previous <= depth:
            return
        self._object_depths[obj] = depth

        children = self._object_children.get(obj)
        if not children:
            return
        for child in children:
            self._set_object_depth(child, depth + 1)

    def get_object_depth(self, obj: z3.ExprRef) -> int:
        return self._object_depths.get(obj, 0)

    def _register_object_value(self, obj: z3.ExprRef, *, depth: int = 0) -> None:
        if obj not in self._tracked_objects:
            self._tracked_objects.append(obj)
        self._set_object_depth(obj, depth)

    def get_tracked_objects(self) -> List[z3.ExprRef]:
        return list(self._tracked_objects)

    def reset_tracked_objects(self) -> None:
        self._tracked_objects.clear()
        self._object_key_hints.clear()
        self._object_depths.clear()
        self._object_children.clear()
        self._object_allowed_keys.clear()

    def note_object_nesting(self, parent: z3.ExprRef, child: z3.ExprRef) -> None:
        if not (self._is_object_expr(parent) and self._is_object_expr(child)):
            return
        if parent.eq(child):
            raise ValueError("Objects cannot contain themselves directly")

        parent_depth = self.get_object_depth(parent)
        self._set_object_depth(parent, parent_depth)
        children = self._object_children.setdefault(parent, set())
        if child not in children:
            children.add(child)
        self._set_object_depth(child, parent_depth + 1)

    def note_object_key_literal(self, obj: z3.ExprRef, key: str) -> None:
        if not key:
            return
        hints = self._object_key_hints.setdefault(obj, set())
        hints.add(key)

    def get_object_key_hints(self, obj: z3.ExprRef) -> Optional[Set[str]]:
        hints = self._object_key_hints.get(obj)
        if not hints:
            return None
        return set(hints)

    def set_object_allowed_keys(self, obj: z3.ExprRef, keys: Iterable[str]) -> None:
        if not self._is_object_expr(obj):
            return
        canonical = {str(key) for key in keys}
        if canonical:
            self._object_allowed_keys[obj] = canonical

    def get_object_allowed_keys(self, obj: z3.ExprRef) -> Optional[Set[str]]:
        allowed = self._object_allowed_keys.get(obj)
        if not allowed:
            return None
        return set(allowed)

    def enforce_object_fuel_bounds(self, slack: int = 1) -> None:
        fuel_slack = max(slack, 0)
        for obj in self._tracked_objects:
            hints = self._object_key_hints.get(obj)
            if not hints:
                continue
            max_keys = len(hints) + fuel_slack
            if max_keys < 1:
                max_keys = 1
            self.solver.add(self.object_fuel(obj) <= z3.IntVal(max_keys))

    def _real_from_python(self, value: Union[int, float]) -> z3.ArithRef:
        if isinstance(value, int):
            return z3.RealVal(value)
        return z3.RealVal(str(value))

    def build_literal(self, literal: Any, *, depth: int = 0) -> Tuple[z3.ExprRef, List[z3.ExprRef]]:
        """Recursively construct a Value for a Python literal."""
        if depth > self.MAX_NESTING_DEPTH:
            raise ValueError(
                f"Literal depth {depth} exceeds MAX_NESTING_DEPTH={self.MAX_NESTING_DEPTH}"
            )

        if literal is None:
            return self.Value.Null, []

        if isinstance(literal, bool):
            return self.Value.Bool(z3.BoolVal(literal)), []

        if isinstance(literal, (int, float)) and not isinstance(literal, bool):
            return self.Value.Number(self._real_from_python(literal)), []

        if isinstance(literal, str):
            return self.Value.String(z3.StringVal(literal)), []

        constraints: List[z3.ExprRef] = []

        if isinstance(literal, list):
            element_values: List[z3.ExprRef] = []
            for item in literal:
                element_value, nested = self.build_literal(item, depth=depth + 1)
                constraints.extend(nested)
                element_values.append(element_value)
            array_length = z3.IntVal(len(element_values))
            constraints.append(array_length <= z3.IntVal(self.MAX_ARRAY_LENGTH))
            constraints.append(array_length >= z3.IntVal(0))
            array_value = self.Value.Array(array_length)
            for idx, element in enumerate(element_values):
                constraints.append(
                    self.array_element_func(array_value, z3.IntVal(idx)) == element
                )
            return array_value, constraints

        if isinstance(literal, dict):
            fuel = z3.IntVal(len(literal) + 1)
            constraints.append(fuel <= z3.IntVal(self.MAX_OBJECT_FIELDS + 1))
            constraints.append(fuel >= z3.IntVal(1))
            
            # Build KeyList and KeyMap
            keys_list = self.KeyList.KeyNil
            entries_map = self.KeyMap.MapNil
            
            for key in reversed(sorted(literal.keys(), key=str)):
                val_expr, nested = self.build_literal(literal[key], depth=depth + 1)
                constraints.extend(nested)
                key_z3 = z3.StringVal(str(key))
                keys_list = self.KeyList.KeyCons(key_z3, keys_list)
                entries_map = self.KeyMap.MapCons(key_z3, val_expr, entries_map)
                
            literal_size = z3.IntVal(len(literal))
            constraints.append(self.keylist_height(keys_list) == literal_size)
            constraints.append(self.keymap_height(entries_map) == literal_size)

            object_value = self.Value.Object(fuel, keys_list, entries_map)
            self._register_object_value(object_value, depth=depth)
            return object_value, constraints

        if isinstance(literal, set):
            elements = sorted(list(literal), key=str)
            element_values: List[z3.ExprRef] = []
            for item in elements:
                element_value, nested = self.build_literal(item, depth=depth + 1)
                constraints.extend(nested)
                element_values.append(element_value)
            size = z3.IntVal(len(element_values))
            constraints.append(size <= z3.IntVal(self.MAX_SET_SIZE))
            constraints.append(size >= z3.IntVal(0))
            set_value = self.Value.Set(size)
            set_symbols: List[z3.ExprRef] = []
            for idx, element in enumerate(element_values):
                symbol = self.set_element_func(set_value, z3.IntVal(idx))
                set_symbols.append(symbol)
                constraints.append(symbol == element)
            if len(set_symbols) > 1:
                constraints.append(z3.Distinct(*set_symbols))
            return set_value, constraints

        # Unsupported literal: fallback to symbolic placeholder of requested depth.
        symbolic = self.create_value('undefined', depth=depth)
        return symbolic, constraints

    # ------------------------------------------------------------------
    # Accessor helpers
    # ------------------------------------------------------------------
    def is_null(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Null(value)

    def is_undefined(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Undefined(value)

    def is_bool(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Bool(value)

    def is_number(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Number(value)

    def is_string(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_String(value)

    def is_array(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Array(value)

    def is_set(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Set(value)

    def is_object(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.is_Object(value)

    def get_bool(self, value: z3.ExprRef) -> z3.BoolRef:
        return self.Value.bool_payload(value)

    def get_number(self, value: z3.ExprRef) -> z3.ArithRef:
        return self.Value.number_payload(value)

    def get_string(self, value: z3.ExprRef) -> z3.SeqRef:
        return self.Value.string_payload(value)

    def array_length(self, array_value: z3.ExprRef) -> z3.ArithRef:
        return self.Value.array_length(array_value)

    def array_get(self, array_value: z3.ExprRef, index: z3.ArithRef) -> z3.ExprRef:
        return self.array_element_func(array_value, index)

    def set_size(self, set_value: z3.ExprRef) -> z3.ArithRef:
        return self.Value.set_size(set_value)

    def set_contains(self, set_value: z3.ExprRef, element: z3.ExprRef) -> z3.BoolRef:
        idx = self._fresh_int('set_idx')
        size = self.set_size(set_value)
        return z3.Exists([idx], z3.And(idx >= 0,
                                       idx < size,
                                       self.value_equal_func(self.set_element_func(set_value, idx), element)))

    def object_fuel(self, object_value: z3.ExprRef) -> z3.ArithRef:
        return self.Value.fuel(object_value)
        
    def object_keys(self, object_value: z3.ExprRef) -> z3.ExprRef:
        return self.Value.keys(object_value)
        
    def object_entries(self, object_value: z3.ExprRef) -> z3.ExprRef:
        return self.Value.entries(object_value)

    def _is_object_expr(self, value: z3.ExprRef) -> bool:
        return z3.is_app(value) and value.decl() == self.Value.Object

    def object_get(self, object_value: z3.ExprRef, key: z3.SeqRef) -> z3.ExprRef:
        return self.object_get_rec(object_value, key)

    def object_has_key(self, object_value: z3.ExprRef, key: z3.SeqRef) -> z3.BoolRef:
        fuel = self.object_fuel(object_value)
        return self.object_has_key_rec(object_value, key, fuel)

    def object_get(self, object_value: z3.ExprRef, key: z3.SeqRef) -> z3.ExprRef:
        fuel = self.object_fuel(object_value)
        return self.object_get_rec(object_value, key, fuel)

    def number_as_int(self, number_value: z3.ExprRef) -> Tuple[z3.ArithRef, z3.BoolRef]:
        int_sym = self._fresh_int('num_int')
        return int_sym, z3.ToReal(int_sym) == self.get_number(number_value)

    # ------------------------------------------------------------------
    # Comparison helpers
    # ------------------------------------------------------------------
    def value_equal(self, left: z3.ExprRef, right: z3.ExprRef) -> z3.BoolRef:
        if left.eq(right):
            return z3.BoolVal(True)

        allowed_keys: Set[str] = set()

        left_allowed = self.get_object_allowed_keys(left)
        if left_allowed:
            allowed_keys.update(left_allowed)

        right_allowed = self.get_object_allowed_keys(right)
        if right_allowed:
            allowed_keys.update(right_allowed)

        if not allowed_keys:
            left_hints = self.get_object_key_hints(left)
            if left_hints:
                allowed_keys.update(left_hints)
            right_hints = self.get_object_key_hints(right)
            if right_hints:
                allowed_keys.update(right_hints)

        if allowed_keys:
            key_tests: List[z3.ExprRef] = [
                self.is_object(left),
                self.is_object(right),
                self.object_fuel(left) == self.object_fuel(right)
            ]
            for literal in sorted(allowed_keys):
                key_z3 = z3.StringVal(literal)
                left_has = self.object_has_key(left, key_z3)
                right_has = self.object_has_key(right, key_z3)
                key_tests.append(left_has == right_has)
                key_tests.append(
                    z3.Implies(
                        left_has,
                        self.value_equal_func(
                            self.object_get(left, key_z3),
                            self.object_get(right, key_z3)
                        )
                    )
                )

            return z3.And(*key_tests)

        return self.value_equal_func(left, right)

    def value_less(self, left: z3.ExprRef, right: z3.ExprRef) -> Tuple[z3.BoolRef, List[z3.ExprRef]]:
        bool_case = z3.And(
            self.is_bool(left),
            self.is_bool(right),
            z3.And(z3.Not(self.get_bool(left)), self.get_bool(right))
        )

        number_case = z3.And(
            self.is_number(left),
            self.is_number(right),
            self.get_number(left) < self.get_number(right)
        )

        string_case = z3.And(
            self.is_string(left),
            self.is_string(right),
            self.get_string(left) < self.get_string(right)
        )

        same_variant_less = z3.Or(bool_case, number_case, string_case)

        return same_variant_less, []

    def value_less_or_equal(self, left: z3.ExprRef, right: z3.ExprRef) -> Tuple[z3.BoolRef, List[z3.ExprRef]]:
        less_expr, constraints = self.value_less(left, right)
        return z3.Or(self.value_equal(left, right), less_expr), constraints

    def value_greater(self, left: z3.ExprRef, right: z3.ExprRef) -> Tuple[z3.BoolRef, List[z3.ExprRef]]:
        return self.value_less(right, left)

    def value_greater_or_equal(self, left: z3.ExprRef, right: z3.ExprRef) -> Tuple[z3.BoolRef, List[z3.ExprRef]]:
        greater_expr, constraints = self.value_greater(left, right)
        return z3.Or(self.value_equal(left, right), greater_expr), constraints

    # ------------------------------------------------------------------
    # Model evaluation helpers
    # ------------------------------------------------------------------
    def evaluate_value(self, model: z3.ModelRef, value: z3.ExprRef, *, model_completion: bool = True, depth: int = 0) -> Any:
        """Convert a Value ADT instance into native Python data."""
        if depth > self.MAX_NESTING_DEPTH + 8:
            return None

        evaluated = model.eval(value, model_completion=model_completion)
        if evaluated is None:
            return None

        if not z3.is_app(evaluated):
            return str(evaluated)

        ctor = evaluated.decl().name()

        if ctor == 'Null':
            return None
        if ctor == 'Undefined':
            return self.undefined_python
        if ctor == 'Bool':
            payload = evaluated.arg(0)
            return z3.is_true(payload)
        if ctor == 'Number':
            payload = evaluated.arg(0)
            return self._real_to_python(payload)
        if ctor == 'String':
            payload = evaluated.arg(0)
            return self._string_to_python(payload)
        if ctor == 'Array':
            return self._evaluate_array(model, value, evaluated, model_completion=model_completion, depth=depth + 1)
        if ctor == 'Set':
            return self._evaluate_set(model, value, evaluated, model_completion=model_completion, depth=depth + 1)
        if ctor == 'Object':
            return self._evaluate_object(model, value, evaluated, model_completion=model_completion, depth=depth + 1)

        return str(evaluated)

    def _real_to_python(self, value: z3.ArithRef) -> Union[int, float]:
        try:
            if z3.is_int_value(value):
                return int(value.as_long())
        except z3.Z3Exception:
            pass

        try:
            if hasattr(value, 'is_int_value') and value.is_int_value():  # type: ignore[attr-defined]
                return int(value.as_long())
        except Exception:
            pass

        try:
            if z3.is_rational_value(value):
                numerator = value.numerator_as_long()
                denominator = value.denominator_as_long()
                if denominator == 1:
                    return int(numerator)
                return numerator / denominator
        except z3.Z3Exception:
            pass

        try:
            decimal = value.as_decimal(20)
            if decimal.endswith('?'):
                decimal = decimal[:-1]
            return float(decimal)
        except z3.Z3Exception:
            pass

        try:
            return float(str(value))
        except ValueError:
            return 0.0

    def _string_to_python(self, value: z3.SeqRef) -> str:
        try:
            if z3.is_string_value(value):
                return value.as_string()
        except z3.Z3Exception:
            pass

        string_repr = str(value)
        if string_repr.startswith('"') and string_repr.endswith('"'):
            return string_repr[1:-1]
        return string_repr

    def _evaluate_array(self, model: z3.ModelRef, value: z3.ExprRef, evaluated: z3.ExprRef,
                        *, model_completion: bool, depth: int) -> List[Any]:
        length_expr = self.array_length(value)
        length = self._int_from_model(model, length_expr, model_completion=model_completion)
        if length is None or length < 0:
            length = 0

        result: List[Any] = []
        for idx in range(length):
            element_expr = self.array_get(value, z3.IntVal(idx))
            element_value = self.evaluate_value(model, element_expr, model_completion=model_completion, depth=depth)
            result.append(element_value)
        return result

    def _evaluate_set(self, model: z3.ModelRef, value: z3.ExprRef, evaluated: z3.ExprRef,
                      *, model_completion: bool, depth: int) -> List[Any]:
        size_expr = self.set_size(value)
        size = self._int_from_model(model, size_expr, model_completion=model_completion)
        if size is None or size < 0:
            size = 0

        elements: List[Any] = []
        for idx in range(size):
            elem_expr = self.set_element_func(value, z3.IntVal(idx))
            elem_value = self.evaluate_value(model, elem_expr, model_completion=model_completion, depth=depth)
            elements.append(elem_value)
        return elements

    def _evaluate_object(self, model: z3.ModelRef, value: z3.ExprRef, evaluated: z3.ExprRef,
                         *, model_completion: bool, depth: int) -> Dict[str, Any]:
        fuel_expr = self.object_fuel(value)
        fuel = self._int_from_model(model, fuel_expr, model_completion=model_completion)
        if fuel is None or fuel <= 0:
            return {}

        keys_expr = self.object_keys(value)
        keys = self._keylist_to_python(model, keys_expr, fuel, model_completion)

        result: Dict[str, Any] = {}
        for key in keys:
            key_expr = z3.StringVal(key)
            value_expr = self.object_get(value, key_expr)
            evaluated_value = model.eval(value_expr, model_completion=model_completion)

            if z3.is_app(evaluated_value) and evaluated_value.decl().name() == 'Undefined':
                continue

            result[key] = self.evaluate_value(model, value_expr, model_completion=model_completion, depth=depth)

        return result

    def _keylist_to_python(self, model: z3.ModelRef, keys_expr: z3.ExprRef, fuel: int, model_completion: bool) -> List[str]:
        keys: List[str] = []
        current = keys_expr
        remaining = max(0, fuel)

        visited = 0
        max_steps = self.MAX_OBJECT_FIELDS + 2

        while remaining > 0 and visited < max_steps:
            evaluated = model.eval(current, model_completion=model_completion)
            if not z3.is_app(evaluated):
                break

            ctor = evaluated.decl().name()
            if ctor == 'KeyNil':
                break
            if ctor != 'KeyCons':
                break

            key_python = self._string_to_python(evaluated.arg(0))
            keys.append(key_python)

            current = evaluated.arg(1)
            remaining -= 1
            visited += 1

        return keys

    def _int_from_model(self, model: z3.ModelRef, expr: z3.ExprRef, *, model_completion: bool) -> Optional[int]:
        try:
            evaluated = model.eval(expr, model_completion=model_completion)
            return self._int_from_z3(evaluated)
        except z3.Z3Exception:
            return None

    def _int_from_z3(self, value: z3.ExprRef) -> Optional[int]:
        try:
            if z3.is_int_value(value):
                return int(value.as_long())
        except z3.Z3Exception:
            return None

        try:
            return int(str(value))
        except (ValueError, TypeError):
            return None

    def _bool_from_model(self, model: z3.ModelRef, expr: z3.ExprRef, *, model_completion: bool) -> bool:
        try:
            evaluated = model.eval(expr, model_completion=model_completion)
            return z3.is_true(evaluated)
        except z3.Z3Exception:
            return False

# ==============================================================================
# Register Window Management
# ==============================================================================

class RegisterWindow:
    """Manages register allocation for rule execution"""
    
    def __init__(
        self,
        rule_name: str,
        definition_index: int,
        value_system: Z3ValueSystem,
        register_types: Optional[Mapping[int, RegorusType]] = None,
    ):
        self.rule_name = rule_name
        self.definition_index = definition_index
        self.value_system = value_system
        self.registers: Dict[int, z3.ExprRef] = {}
        self.register_names: Dict[int, str] = {}
        self.set_elements: Dict[int, List[z3.ExprRef]] = {}
        self.object_fields: Dict[int, List[Tuple[z3.ExprRef, z3.ExprRef]]] = {}
        self.register_types: Dict[int, RegorusType] = dict(register_types or {})
        self.typed_registers: Dict[int, z3.ExprRef] = {}
        
    def get_register_name(self, reg_index: int) -> str:
        """Get register name"""
        if reg_index not in self.register_names:
            if reg_index == 0:
                if self.definition_index == 0:
                    name = f"{self.rule_name}_result"
                else:
                    name = f"{self.rule_name}_def{self.definition_index}_result"
            else:
                name = f"{self.rule_name}_def{self.definition_index}_r{reg_index}"
            self.register_names[reg_index] = name
        return self.register_names[reg_index]
    
    def get_register(self, reg_index: int) -> z3.ExprRef:
        """Get or create register"""
        if reg_index not in self.registers:
            name = self.get_register_name(reg_index)
            self.registers[reg_index] = z3.Const(name, self.value_system.Value)
        return self.registers[reg_index]
    
    def set_register(self, reg_index: int, value: z3.ExprRef, typed: Optional[z3.ExprRef] = None):
        """Set register value and optionally its concrete typed expression."""
        self.registers[reg_index] = value
        if typed is None:
            self.typed_registers.pop(reg_index, None)
        else:
            self.typed_registers[reg_index] = typed

    def get_register_type(self, reg_index: int) -> Optional[RegorusType]:
        return self.register_types.get(reg_index)

    def get_typed_register(self, reg_index: int) -> Optional[z3.ExprRef]:
        return self.typed_registers.get(reg_index)

    def ensure_typed_register(self, reg_index: int) -> Optional[z3.ExprRef]:
        typed = self.typed_registers.get(reg_index)
        if typed is not None:
            return typed

        reg_type = self.register_types.get(reg_index)
        if reg_type is None or reg_type.is_unknown():
            return None

        value_expr = self.get_register(reg_index)
        typed = self._derive_typed_from_value(value_expr, reg_type)
        if typed is not None:
            self.typed_registers[reg_index] = typed
        return typed

    def _derive_typed_from_value(self, value_expr: z3.ExprRef, reg_type: RegorusType) -> Optional[z3.ExprRef]:
        if isinstance(reg_type, PrimitiveType):
            if reg_type.kind is PrimitiveKind.STRING:
                return self.value_system.get_string(value_expr)
            if reg_type.kind is PrimitiveKind.BOOL:
                return self.value_system.get_bool(value_expr)
            if reg_type.kind is PrimitiveKind.NUMBER:
                return self.value_system.get_number(value_expr)
            return None

        if isinstance(reg_type, NumberLiteral):
            return self.value_system.get_number(value_expr)

        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                candidate = self._derive_typed_from_value(value_expr, member)
                if candidate is not None:
                    return candidate
            return None

        return None

# ==============================================================================
# RVM Instruction Handler with Dispatcher
# ==============================================================================

class RVMInstructionHandler:
    """Handles RVM instruction translation with dispatcher pattern"""
    
    def __init__(self, value_system: Z3ValueSystem, program: RVMProgram):
        self.value_system = value_system
        self.program = program
        self.solver = value_system.solver
        self.converter: Optional['RealRVMToZ3Converter'] = None
        
        # Execution context
        self.current_window: Optional[RegisterWindow] = None
        self.rule_stack: List[str] = []
        self.loop_stack: List[Dict[str, Any]] = []
        self.comprehension_stack: List[Dict[str, Any]] = []
        self._loop_iteration_counter = 0
        
        # Input/data tracking
        self.input_register: Optional[int] = None
        self.data_register: Optional[int] = None

        # Branch context
        self.current_branch_rule: Optional[str] = None
        self.current_branch_guard: Optional[z3.BoolRef] = None

        # Literal cache to avoid reconstructing identical values
        self.literal_cache: Dict[int, z3.ExprRef] = {}

        # Cached input/data values to avoid rebuilding the same structures
        self._input_value: Optional[z3.ExprRef] = None
        self._data_value: Optional[z3.ExprRef] = None

    # Static type inference results per rule
        self.rule_type_info: Dict[int, RuleInferenceResult] = {}
        
        # Create instruction dispatcher (regorus opcodes)
        self.instruction_handlers: Dict[str, Callable] = {
            'Load': self._handle_load_literal,  # Load literal in regorus
            'LoadInput': self._handle_load_input,
            'LoadData': self._handle_load_data,
            'LoadNull': self._handle_load_null,
            'LoadUndefined': self._handle_load_undefined,
            'LoadTrue': self._handle_load_true,  
            'LoadFalse': self._handle_load_false,
            'LoadBool': self._handle_load_bool,  # LoadBool instruction
            'Move': self._handle_move,
            'RuleInit': self._handle_rule_init,
            'RuleReturn': self._handle_rule_return,
            'CallRule': self._handle_call_rule,
            'Return': self._handle_return,
            'BuiltinCall': self._handle_builtin_call,
            'IndexLiteral': self._handle_index_literal,
            'Eq': self._handle_eq,
            'Assert': self._handle_assert,
            'Add': self._handle_add,
            'Sub': self._handle_sub,
            'Mul': self._handle_mul,
            'Div': self._handle_div,
            'Mod': self._handle_mod,
            'Equal': self._handle_equal,
            'NotEqual': self._handle_not_equal,
            'LessThan': self._handle_less_than,
            'LessThanOrEqual': self._handle_less_than_or_equal,
            'GreaterThan': self._handle_greater_than,
            'GreaterThanOrEqual': self._handle_greater_than_or_equal,
            'Ge': self._handle_greater_than_or_equal,
            'And': self._handle_and,
            'Or': self._handle_or,
            'Not': self._handle_not,
            'ArrayGet': self._handle_array_get,
            'ArrayLength': self._handle_array_length,
            'ObjectGet': self._handle_object_get,
            'ObjectHasKey': self._handle_object_has_key,
            'ObjectCreate': self._handle_object_create,
            'ObjectSet': self._handle_object_set,
            'SetContains': self._handle_set_contains,
            'SetAdd': self._handle_set_add,
            'Jump': self._handle_jump,
            'JumpIfTrue': self._handle_jump_if_true,
            'SetAdd': self._handle_set_add,
            'JumpIfFalse': self._handle_jump_if_false,
            'JumpIfDefined': self._handle_jump_if_defined,
            'JumpIfUndefined': self._handle_jump_if_undefined,
            'CallRule': self._handle_call_rule,
            'Return': self._handle_return,
            'LoopStart': self._handle_loop_start,
            'LoopNext': self._handle_loop_next,
            'LoopEnd': self._handle_loop_end,
            'ComprehensionBegin': self._handle_comprehension_begin,
            'ComprehensionYield': self._handle_comprehension_yield,
            'ComprehensionEnd': self._handle_comprehension_end,
            'AssertCondition': self._handle_assert_condition,
            'ChainedIndex': self._handle_chained_index,
            'Gt': self._handle_gt,
            'Lt': self._handle_lt,
            'Le': self._handle_less_than_or_equal,
        }
    
    def handle_instruction(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Dispatch instruction to appropriate handler"""
        handler = self.instruction_handlers.get(instr.opcode)
        if handler is None:
            raise NotImplementedError(f"Instruction '{instr.opcode}' is not supported in legacy conversion mode")
        
        try:
            return handler(instr)
        except NotImplementedError:
            # Re-raise NotImplementedError to signal unsupported operations
            raise
        except Exception as e:
            print(f"Error handling {instr.opcode}: {e}")
            return []

    def _register_type(self, reg_index: int) -> Optional[RegorusType]:
        if not self.current_window:
            return None
        return self.current_window.get_register_type(reg_index)

    def _build_typed_literal(self, literal_value: Any, reg_type: Optional[RegorusType]) -> Optional[z3.ExprRef]:
        if reg_type is None or reg_type.is_unknown():
            return None

        if isinstance(reg_type, PrimitiveType):
            if reg_type.kind is PrimitiveKind.STRING and isinstance(literal_value, str):
                return z3.StringVal(literal_value)
            if reg_type.kind is PrimitiveKind.BOOL and isinstance(literal_value, bool):
                return z3.BoolVal(literal_value)
            if reg_type.kind is PrimitiveKind.NUMBER and isinstance(literal_value, (int, float)):
                return z3.RealVal(str(literal_value))
            return None

        if isinstance(reg_type, NumberLiteral) and isinstance(literal_value, (int, float)):
            return z3.RealVal(str(literal_value))

        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                candidate = self._build_typed_literal(literal_value, member)
                if candidate is not None:
                    return candidate
            return None

        return None

    def _hint_dynamic_object_keys(self, object_value: z3.ExprRef) -> None:
        if self.converter is None:
            return

        candidate_keys: Set[str] = set()
        if self.current_branch_rule:
            candidate_keys.update(self.converter.get_rule_key_literals(self.current_branch_rule))
        candidate_keys.update(self.converter.get_global_key_literals())

        if not candidate_keys:
            return

        existing_allowed = self.value_system.get_object_allowed_keys(object_value) or set()
        merged_allowed = set(existing_allowed)
        for key_literal in candidate_keys:
            self.value_system.note_object_key_literal(object_value, key_literal)
            merged_allowed.add(key_literal)

        if merged_allowed:
            self.value_system.set_object_allowed_keys(object_value, merged_allowed)
    
    # Literal loading instructions
    def _handle_load_literal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadLiteral: Load literal value into register"""
        literal_index, target_reg = instr.args[0], instr.args[1]
        
        if literal_index >= len(self.program.literals):
            return []
        
        value, constraints = self._get_or_create_literal_value(literal_index)

        literal_value = self.program.literals[literal_index]
        reg_type = self._register_type(target_reg)
        typed_expr = self._build_typed_literal(literal_value, reg_type)

        self.current_window.set_register(target_reg, value, typed=typed_expr)
        return constraints

    def _get_or_create_literal_value(self, literal_index: int) -> Tuple[z3.ExprRef, List[z3.ExprRef]]:
        """Create (or reuse) the Value expression for a literal table entry."""
        if literal_index in self.literal_cache:
            return self.literal_cache[literal_index], []

        literal_value = self.program.literals[literal_index]
        value, constraints = self._build_literal_value(literal_value)
        self.literal_cache[literal_index] = value
        return value, constraints

    def _build_literal_value(self, literal_value: Any) -> Tuple[z3.ExprRef, List[z3.ExprRef]]:
        """Delegates literal construction to the ADT-aware value system."""
        return self.value_system.build_literal(literal_value)
    
    def _handle_load_input(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadInput: Load input document"""
        target_reg = instr.args[0]
        self.input_register = target_reg
        
        # Create symbolic input value only once
        if self._input_value is None:
            self._input_value = self.value_system.create_value('object')
            constraints = [self.value_system.is_object(self._input_value)]
        else:
            constraints = []
        input_value = self._input_value
        
        self.current_window.set_register(target_reg, input_value)
        return constraints
    
    def _handle_load_data(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadData: Load data document"""
        target_reg = instr.args[0]
        self.data_register = target_reg
        
        # Create symbolic data value only once
        if self._data_value is None:
            self._data_value = self.value_system.create_value('object')
            constraints = [self.value_system.is_object(self._data_value)]
        else:
            constraints = []
        data_value = self._data_value
        
        self.current_window.set_register(target_reg, data_value)
        return constraints
    
    def _handle_load_null(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadNull: Load null value"""
        target_reg = instr.args[0]
        null_value = self.value_system.create_value('null')
        constraints = [self.value_system.is_null(null_value)]
        
        self.current_window.set_register(target_reg, null_value)
        return constraints
    
    def _handle_load_undefined(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadUndefined: Load undefined value"""
        target_reg = instr.args[0]
        undefined_value = self.value_system.create_value('undefined')
        constraints = [self.value_system.is_undefined(undefined_value)]
        
        self.current_window.set_register(target_reg, undefined_value)
        return constraints
    
    def _handle_load_true(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadTrue: Load boolean true"""
        target_reg = instr.args[0]
        true_value = self.value_system.create_value('bool', payload=True)
        constraints = [self.value_system.is_bool(true_value)]
        
        self.current_window.set_register(target_reg, true_value)
        return constraints
    
    def _handle_load_false(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadFalse: Load boolean false"""
        target_reg = instr.args[0]
        false_value = self.value_system.create_value('bool', payload=False)
        constraints = [self.value_system.is_bool(false_value)]
        
        self.current_window.set_register(target_reg, false_value)
        return constraints
    
    def _handle_move(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Move: Copy value from source to target register"""
        source_reg, target_reg = instr.args[0], instr.args[1]
        source_value = self.current_window.get_register(source_reg)
        typed_expr = None
        if self.current_window is not None:
            typed_expr = self.current_window.get_typed_register(source_reg)
        self.current_window.set_register(target_reg, source_value, typed=typed_expr)
        return []

    def _handle_index_literal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """IndexLiteral: Index a collection using a literal value"""
        container_reg, literal_idx, dest_reg = instr.args[0], instr.args[1], instr.args[2]
        container_val = self.current_window.get_register(container_reg)
        
        # Get the literal key from the literal table
        if literal_idx >= len(self.program.literals):
            return []
            
        literal_key = self.program.literals[literal_idx]
        
        # Handle different collection types
        if isinstance(literal_key, str):
            if self.converter is not None:
                self.converter.record_key_literal(literal_key, self.current_branch_rule)
            # Object field access: container[key]
            key_z3 = z3.StringVal(literal_key)
            result = self.value_system.object_get(
                container_val,
                key_z3
            )
            
            constraints = [
                self.value_system.is_object(container_val),
                # Key must exist in object for the access to be valid
                self.value_system.object_has_key(container_val, key_z3),
                z3.Not(self.value_system.is_undefined(result))
            ]
            
        elif isinstance(literal_key, int):
            # Array index access: container[index]
            index_z3 = z3.IntVal(literal_key)
            result = self.value_system.array_get(container_val, index_z3)
            
            constraints = [
                self.value_system.is_array(container_val),
                # Index must be within bounds (using Z3 constraints)
                index_z3 >= 0,
                index_z3 < self.value_system.array_length(container_val)
            ]
            
        else:
            raise ValueError(
                f"IndexLiteral only supports string or integer literals, got {literal_key!r} "
                f"(type {type(literal_key).__name__})"
            )
        
        # Store the result
        self.current_window.set_register(dest_reg, result)
        return constraints

    # Arithmetic operations
    def _handle_add(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Add: Arithmetic addition"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('number')

        constraints = [
            self.value_system.is_number(left_val),
            self.value_system.is_number(right_val),
            self.value_system.is_number(result),
            self.value_system.get_number(result) ==
                self.value_system.get_number(left_val) +
                self.value_system.get_number(right_val)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_sub(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Sub: Arithmetic subtraction"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)
        result = self.value_system.create_value('number')

        constraints = [
            self.value_system.is_number(left_val),
            self.value_system.is_number(right_val),
            self.value_system.is_number(result),
            self.value_system.get_number(result) ==
                self.value_system.get_number(left_val) -
                self.value_system.get_number(right_val)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_mul(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Mul: Arithmetic multiplication"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)
        result = self.value_system.create_value('number')

        constraints = [
            self.value_system.is_number(left_val),
            self.value_system.is_number(right_val),
            self.value_system.is_number(result),
            self.value_system.get_number(result) == 
                self.value_system.get_number(left_val) *
                self.value_system.get_number(right_val)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_div(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Div: Arithmetic division"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)
        result = self.value_system.create_value('number')

        right_number = self.value_system.get_number(right_val)
        left_number = self.value_system.get_number(left_val)

        constraints = [
            self.value_system.is_number(left_val),
            self.value_system.is_number(right_val),
            self.value_system.is_number(result),
            right_number != 0,  # Avoid division by zero
            self.value_system.get_number(result) == left_number / right_number
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_mod(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Mod: Arithmetic modulo"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)
        result = self.value_system.create_value('number')

        left_number = self.value_system.get_number(left_val)
        right_number = self.value_system.get_number(right_val)
        int_left, left_int_constraint = self.value_system.number_as_int(left_val)
        int_right, right_int_constraint = self.value_system.number_as_int(right_val)

        constraints = [
            self.value_system.is_number(left_val),
            self.value_system.is_number(right_val),
            self.value_system.is_number(result),
            right_number != 0,
            left_int_constraint,
            right_int_constraint,
            int_right != 0,
            self.value_system.get_number(result) == z3.ToReal(z3.Mod(int_left, int_right))
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    # Comparison operations
    def _handle_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Equal: Value equality comparison - typed mode only"""
        raise NotImplementedError(
            "Equal instruction requires typed conversion mode. "
            "Use Eq instruction or ensure type inference is enabled."
        )
    
    def _handle_not_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """NotEqual: Value inequality comparison - requires typed mode"""
        raise NotImplementedError(
            "NotEqual instruction requires typed conversion mode. "
            "Generic Value-based inequality is no longer supported. "
            "Ensure type inference is enabled and types can be resolved for all registers."
        )
    
    def _handle_less_than(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LessThan: Numeric less than comparison - requires typed mode"""
        raise NotImplementedError(
            "LessThan instruction requires typed conversion mode. "
            "Generic Value-based comparison is no longer supported. "
            "Use Lt instruction in typed mode or ensure type inference is enabled."
        )
    
    def _handle_less_than_or_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LessThanOrEqual: Numeric less than or equal comparison - requires typed mode"""
        raise NotImplementedError(
            "LessThanOrEqual instruction requires typed conversion mode. "
            "Generic Value-based comparison is no longer supported. "
            "Use Le instruction in typed mode or ensure type inference is enabled."
        )
    
    def _handle_greater_than(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Gt: Greater than comparison - requires typed mode"""
        raise NotImplementedError(
            "GreaterThan instruction requires typed conversion mode. "
            "Generic Value-based comparison is no longer supported. "
            "Use Gt instruction in typed mode or ensure type inference is enabled."
        )

    def _handle_greater_than_or_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """GreaterThanOrEqual: Numeric greater than or equal comparison - requires typed mode"""
        raise NotImplementedError(
            "GreaterThanOrEqual instruction requires typed conversion mode. "
            "Generic Value-based comparison is no longer supported. "
            "Use Ge instruction in typed mode or ensure type inference is enabled."
        )
    
    # Logical operations
    def _handle_and(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """And: Logical AND"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_bool(left_val),
            self.value_system.is_bool(right_val),
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == 
                z3.And(self.value_system.get_bool(left_val),
                       self.value_system.get_bool(right_val))
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_or(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Or: Logical OR"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_bool(left_val),
            self.value_system.is_bool(right_val),
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == 
                z3.Or(self.value_system.get_bool(left_val),
                      self.value_system.get_bool(right_val))
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_not(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Not: Logical NOT"""
        source_reg, target_reg = instr.args[0], instr.args[1]
        source_val = self.current_window.get_register(source_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_bool(source_val),
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == 
                z3.Not(self.value_system.get_bool(source_val))
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    # Collection operations
    def _handle_array_get(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ArrayGet: Get array element by index"""
        array_reg, index_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        array_val = self.current_window.get_register(array_reg)
        index_val = self.current_window.get_register(index_reg)

        index_int, index_constraint = self.value_system.number_as_int(index_val)
        result = self.value_system.array_get(array_val, index_int)

        constraints = [
            self.value_system.is_array(array_val),
            self.value_system.is_number(index_val),
            index_constraint,
            index_int >= 0,
            index_int < self.value_system.array_length(array_val)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_array_length(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ArrayLength: Get array length"""
        array_reg, target_reg = instr.args[0], instr.args[1]
        array_val = self.current_window.get_register(array_reg)
        
        result = self.value_system.create_value('number')

        length_expr = self.value_system.array_length(array_val)
        constraints = [
            self.value_system.is_array(array_val),
            self.value_system.is_number(result),
            self.value_system.get_number(result) == z3.ToReal(length_expr)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_object_get(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ObjectGet: Get object field by key"""
        object_reg, key_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        object_val = self.current_window.get_register(object_reg)
        key_val = self.current_window.get_register(key_reg)
        
        key_string = self.value_system.get_string(key_val)

        result = self.value_system.object_get(object_val, key_string)

        constraints = [
            self.value_system.is_object(object_val),
            self.value_system.is_string(key_val),
            self.value_system.object_has_key(object_val, key_string)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_object_has_key(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ObjectHasKey: Check if object has key"""
        object_reg, key_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        object_val = self.current_window.get_register(object_reg)
        key_val = self.current_window.get_register(key_reg)

        result = self.value_system.create_value('bool')
        key_string = self.value_system.get_string(key_val)

        constraints = [
            self.value_system.is_object(object_val),
            self.value_system.is_string(key_val),
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == self.value_system.object_has_key(object_val, key_string)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints

    def _handle_object_create(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ObjectCreate: Allocate object literal from parameters"""
        if len(instr.args) < 1 or not self.program:
            return []

        params_index = instr.args[0]
        if params_index >= len(self.program.object_create_params):
            return []

        params = self.program.object_create_params[params_index]
        dest_reg = params.get('dest')
        if dest_reg is None:
            return []

        window = self.current_window
        if window is None:
            return []

        guard = self.current_branch_guard
        constraints: List[z3.ExprRef] = []
        allowed_keys: Set[str] = set()

        def add(expr: z3.BoolRef) -> None:
            if guard is None:
                constraints.append(expr)
            else:
                constraints.append(z3.Implies(guard, expr))

        object_value = self.value_system.create_value('object')
        add(self.value_system.is_object(object_value))

        window.set_register(dest_reg, object_value)
        assigned_fields = window.object_fields.setdefault(dest_reg, [])

        template_idx = params.get('template_literal_idx')
        template_literal = None
        if template_idx is not None and template_idx < len(self.program.literals):
            template_literal = self.program.literals[template_idx]

        literal_fields = params.get('literal_key_fields', []) or []
        dynamic_keys: Set[str] = set()
        for key_idx, _ in literal_fields:
            if key_idx >= len(self.program.literals):
                continue
            key_literal = self.program.literals[key_idx]
            dynamic_keys.add(str(key_literal))

        if isinstance(template_literal, dict):
            for key, raw_value in template_literal.items():
                key_str = str(key)
                if self.converter is not None:
                    self.converter.record_key_literal(key_str, self.current_branch_rule)
                if key_str in dynamic_keys:
                    continue
                if isinstance(raw_value, str) and raw_value == "<undefined>":
                    continue

                literal_value, literal_constraints = self._build_literal_value(raw_value)
                for lit_constraint in literal_constraints:
                    add(lit_constraint)

                key_z3 = z3.StringVal(key_str)
                field_expr = self.value_system.object_get(object_value, key_z3)
                self.value_system.note_object_key_literal(object_value, key_str)
                allowed_keys.add(key_str)
                add(self.value_system.object_has_key(object_value, key_z3))
                add(self.value_system.value_equal(field_expr, literal_value))
                self.value_system.note_object_nesting(object_value, literal_value)

        for key_idx, value_reg in literal_fields:
            if key_idx >= len(self.program.literals):
                continue
            key_literal = self.program.literals[key_idx]
            key_z3 = z3.StringVal(str(key_literal))
            if self.converter is not None:
                self.converter.record_key_literal(key_literal, self.current_branch_rule)
            value_expr = window.get_register(value_reg)
            assigned_fields.append((key_z3, value_expr))

            field_expr = self.value_system.object_get(object_value, key_z3)
            self.value_system.note_object_key_literal(object_value, str(key_literal))
            allowed_keys.add(str(key_literal))
            add(field_expr == value_expr)
            add(self.value_system.object_has_key(object_value, key_z3))
            self.value_system.note_object_nesting(object_value, value_expr)

        for key_reg, value_reg in params.get('fields', []) or []:
            key_value = window.get_register(key_reg)
            value_expr = window.get_register(value_reg)
            key_z3 = self.value_system.get_string(key_value)

            assigned_fields.append((key_z3, value_expr))

            add(self.value_system.is_string(key_value))

            if z3.is_string_value(key_z3):
                key_literal = key_z3.as_string()
                self.value_system.note_object_key_literal(object_value, key_literal)
                allowed_keys.add(key_literal)
            else:
                self._hint_dynamic_object_keys(object_value)

            field_expr = self.value_system.object_get(object_value, key_z3)
            add(field_expr == value_expr)
            add(self.value_system.object_has_key(object_value, key_z3))
            self.value_system.note_object_nesting(object_value, value_expr)

        if allowed_keys:
            self.value_system.set_object_allowed_keys(object_value, allowed_keys)

        return constraints
    
    def _handle_set_contains(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """SetContains: Check if set contains element"""
        set_reg, element_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        set_val = self.current_window.get_register(set_reg)
        element_val = self.current_window.get_register(element_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_set(set_val),
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) ==
                self.value_system.set_contains(set_val, element_val)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints

    def _handle_set_add(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """SetAdd: Add element to partial set"""
        if len(instr.args) < 2:
            return []

        set_reg, value_reg = instr.args[0], instr.args[1]
        window = self.current_window
        if window is None:
            return []

        set_value = window.get_register(set_reg)
        value_expr = window.get_register(value_reg)

        elements = window.set_elements.setdefault(set_reg, [])
        idx = len(elements)
        elements.append(value_expr)

        element_slot = self.value_system.set_element_func(set_value, z3.IntVal(idx))

        guard = self.current_branch_guard
        constraints: List[z3.ExprRef] = []

        if guard is None:
            constraints.extend([
                self.value_system.is_set(set_value),
                element_slot == value_expr,
                self.value_system.set_size(set_value) == z3.IntVal(idx + 1)
            ])
        else:
            constraints.extend([
                z3.Implies(guard, self.value_system.is_set(set_value)),
                z3.Implies(guard, element_slot == value_expr),
                z3.Implies(guard, self.value_system.set_size(set_value) == z3.IntVal(idx + 1))
            ])

        return constraints

    def _handle_object_set(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ObjectSet: Assign key/value in partial object"""
        if len(instr.args) < 3:
            return []

        obj_reg, key_reg, value_reg = instr.args[0], instr.args[1], instr.args[2]
        window = self.current_window
        if window is None:
            return []

        object_value = window.get_register(obj_reg)
        key_value = window.get_register(key_reg)
        field_value = window.get_register(value_reg)

        assigned_fields = window.object_fields.setdefault(obj_reg, [])

        key_z3 = self.value_system.get_string(key_value)
        key_z3_simplified = z3.simplify(key_z3)

        assigned_fields.append((key_z3_simplified, field_value))

        guard = self.current_branch_guard
        constraints: List[z3.ExprRef] = []

        def _constrain(expr: z3.BoolRef) -> None:
            if guard is None:
                constraints.append(expr)
            else:
                constraints.append(z3.Implies(guard, expr))

        _constrain(self.value_system.is_object(object_value))
        _constrain(self.value_system.is_string(key_value))

        if z3.is_string_value(key_z3_simplified):
            key_literal = key_z3_simplified.as_string()
            if self.converter is not None:
                self.converter.record_key_literal(key_literal, self.current_branch_rule)
            self.value_system.note_object_key_literal(object_value, key_literal)
            existing_allowed = self.value_system.get_object_allowed_keys(object_value) or set()
            existing_allowed.add(key_literal)
            self.value_system.set_object_allowed_keys(object_value, existing_allowed)
        else:
            self._hint_dynamic_object_keys(object_value)

        result_field = self.value_system.object_get(object_value, key_z3_simplified)
        _constrain(result_field == field_value)
        _constrain(self.value_system.object_has_key(object_value, key_z3_simplified))
        self.value_system.note_object_nesting(object_value, field_value)

        return constraints
    
    # Control flow (simplified for now - full implementation would handle jumps properly)
    def _handle_jump(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Jump: Unconditional jump"""
        # In Z3 model, we don't need to handle jumps explicitly
        return []
    
    def _handle_jump_if_true(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """JumpIfTrue: Conditional jump if true"""
        return []
    
    def _handle_jump_if_false(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """JumpIfFalse: Conditional jump if false"""
        return []
    
    def _handle_jump_if_defined(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """JumpIfDefined: Jump if value is defined"""
        return []
    
    def _handle_jump_if_undefined(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """JumpIfUndefined: Jump if value is undefined"""
        return []
    
    # Rule operations (simplified)
    def _handle_call_rule(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """CallRule: Call another rule"""
        if len(instr.args) < 2:
            return []

        rule_index, dest_reg = instr.args[0], instr.args[1]
        if self.converter is None:
            raise ValueError("CallRule handler requires converter reference")

        callee_result = self.converter.get_rule_result_register_by_index(rule_index)
        typed_expr = self.converter.get_rule_result_typed_by_index(rule_index)
        self.current_window.set_register(dest_reg, callee_result, typed=typed_expr)

        return []
    
    def _handle_return(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Return: Return from rule"""
        return []

    def _get_builtin_call_metadata(self, params_index: Optional[int]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        if params_index is None:
            return None, None
        params_list = getattr(self.program, "builtin_call_params", []) or []
        if params_index < 0 or params_index >= len(params_list):
            return None, None

        params = params_list[params_index]
        builtin_index = params.get("builtin_index")
        builtin_name: Optional[str] = None
        info_table = getattr(self.program, "builtin_info_table", []) or []
        if isinstance(builtin_index, int) and 0 <= builtin_index < len(info_table):
            builtin_name = info_table[builtin_index].get("name")
        if not builtin_name:
            builtin_name = params.get("builtin")
        return builtin_name, params

    def _handle_builtin_call(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """BuiltinCall: Invoke rego builtin function"""
        if self.current_window is None:
            return []

        if not instr.args:
            return []

        params_index = instr.args[0]
        builtin_name, params = self._get_builtin_call_metadata(params_index)
        if params is None:
            raise ValueError(f"BuiltinCall params_index {params_index} not found")

        dest_reg = params.get("dest")
        if dest_reg is None:
            raise ValueError("BuiltinCall parameters missing destination register")

        raw_args = params.get("args") or []
        num_args = params.get("num_args")
        if isinstance(num_args, int) and num_args >= 0:
            arg_regs = [raw_args[i] for i in range(min(num_args, len(raw_args)))]
        else:
            arg_regs = list(raw_args)

        name = (builtin_name or "").lower()

        if name == "count":
            return self._handle_builtin_count(dest_reg, arg_regs)

        raise NotImplementedError(f"Builtin '{builtin_name}' is not supported in legacy conversion mode")

    def _handle_builtin_count(self, dest_reg: int, arg_regs: List[int]) -> List[z3.ExprRef]:
        if not arg_regs:
            raise ValueError("Builtin 'count' expects at least one argument")

        arg_reg = arg_regs[0]
        window = self.current_window
        value_system = self.value_system

        collection_value = window.get_register(arg_reg)
        result_constraints: List[z3.ExprRef] = []

        size_int = value_system._fresh_int('count_size')
        is_array = value_system.is_array(collection_value)
        is_set = value_system.is_set(collection_value)

        array_size = value_system.array_length(collection_value)
        set_size = value_system.set_size(collection_value)

        result_constraints.append(z3.Or(is_array, is_set))
        result_constraints.append(z3.Implies(is_array, size_int == array_size))
        result_constraints.append(z3.Implies(is_set, size_int == set_size))
        result_constraints.append(size_int >= z3.IntVal(0))

        numeric_result = value_system.Value.Number(z3.ToReal(size_int))
        window.set_register(dest_reg, numeric_result)

        return result_constraints
    
    # Loop operations (simplified - full implementation would use quantifiers)
    def _handle_loop_start(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoopStart: Start loop iteration"""
        if not self.program or self.current_window is None or len(instr.args) < 1:
            return []

        params_index = instr.args[0]
        params_list = getattr(self.program, "loop_params", []) or []
        if not (0 <= params_index < len(params_list)):
            return []

        params = params_list[params_index] or {}
        collection_reg = params.get("collection")
        value_reg = params.get("value_reg")
        key_reg = params.get("key_reg")
        mode = params.get("mode", "ForEach")

        if collection_reg is None or value_reg is None:
            return []

        window = self.current_window
        collection_value = window.get_register(collection_reg)
        guard = self.current_branch_guard

        constraints: List[z3.ExprRef] = []

        def add(expr: z3.BoolRef) -> None:
            if guard is None:
                constraints.append(expr)
            else:
                constraints.append(z3.Implies(guard, expr))

        self._loop_iteration_counter += 1
        name_root = (self.current_branch_rule or "loop").replace(".", "_")
        index_symbol = z3.Int(f"{name_root}_idx_{params_index}_{self._loop_iteration_counter}")

        is_array = self.value_system.is_array(collection_value)
        array_length = self.value_system.array_length(collection_value)

        add(is_array)
        add(z3.Implies(is_array, index_symbol >= z3.IntVal(0)))
        add(z3.Implies(is_array, index_symbol < array_length))

        element_expr = self.value_system.array_get(collection_value, index_symbol)
        add(z3.Implies(is_array, z3.Not(self.value_system.is_undefined(element_expr))))
        window.set_register(value_reg, element_expr)

        if key_reg is not None:
            key_value = self.value_system.create_value('number')
            window.set_register(key_reg, key_value)
            add(self.value_system.is_number(key_value))
            add(z3.Implies(is_array, self.value_system.get_number(key_value) == z3.ToReal(index_symbol)))

        self.loop_stack.append({
            "params_index": params_index,
            "index": index_symbol,
            "collection_reg": collection_reg,
            "value_reg": value_reg,
            "key_reg": key_reg,
            "mode": mode,
        })

        return constraints
    
    def _handle_loop_next(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoopNext: Next loop iteration"""
        return []
    
    def _handle_loop_end(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoopEnd: End loop"""
        if self.loop_stack:
            self.loop_stack.pop()
        return []
    
    # Comprehension operations (simplified)
    def _handle_comprehension_begin(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ComprehensionBegin: Start comprehension"""
        return []
    
    def _handle_comprehension_yield(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ComprehensionYield: Yield comprehension element"""
        return []
    
    def _handle_comprehension_end(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ComprehensionEnd: End comprehension"""
        return []
    
    def _handle_assert_condition(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """AssertCondition: Assert condition is true"""
        condition_reg = instr.args[0]
        condition_val = self.current_window.get_register(condition_reg)
        
        # Add constraint that condition must be true
        constraints = [
            self.value_system.is_bool(condition_val)
        ]

        condition_bool = self.value_system.get_bool(condition_val)
        if self.current_branch_guard is None:
            constraints.append(condition_bool == z3.BoolVal(True))
        else:
            constraints.append(z3.Implies(self.current_branch_guard, condition_bool == z3.BoolVal(True)))
        
        return constraints
    
    def _handle_rule_init(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """RuleInit: Initialize rule evaluation"""
        # Args: [rule_index, result_reg]
        # This sets up the rule evaluation context
        constraints: List[z3.ExprRef] = []
        if len(instr.args) < 2:
            return constraints

        rule_index, result_reg = instr.args[0], instr.args[1]
        window = self.current_window
        if window is None:
            return constraints

        rule = self.program.rules[rule_index]

        kind = rule.kind.lower()

        if kind == "partialset":
            empty_set = self.value_system.create_value('set')
            window.set_register(result_reg, empty_set)
            window.set_elements[result_reg] = []
            constraints.append(self.value_system.is_set(empty_set))
        elif kind == "partialobject":
            empty_object = self.value_system.create_value('object')
            window.set_register(result_reg, empty_object)
            window.object_fields[result_reg] = []
            constraints.append(self.value_system.is_object(empty_object))

        return constraints
    
    def _handle_rule_return(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """RuleReturn: Return from rule evaluation"""
        # End of rule - no additional constraints needed
        return []
    
    def _handle_load_bool(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoadBool: Load boolean constant"""
        dest_reg, bool_value = instr.args[0], instr.args[1]
        bool_val = self.value_system.create_value('bool', payload=bool_value)
        constraints = [self.value_system.is_bool(bool_val)]
        
        self.current_window.set_register(dest_reg, bool_val)
        return constraints
    

    
    def _handle_eq(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Eq: Equality comparison - requires typed mode"""
        raise NotImplementedError(
            "Eq instruction requires typed conversion mode. "
            "Generic Value-based equality is no longer supported. "
            "Ensure type inference is enabled and types can be resolved for all registers."
        )
    
    def _handle_assert(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Assert: Assert condition is true"""
        condition_reg = instr.args[0]
        condition_val = self.current_window.get_register(condition_reg)
        
        bool_expr = self.value_system.get_bool(condition_val)
        constraints = [self.value_system.is_bool(condition_val)]

        if self.current_branch_guard is None:
            constraints.append(bool_expr == z3.BoolVal(True))
        else:
            constraints.append(z3.Implies(self.current_branch_guard, bool_expr == z3.BoolVal(True)))

        return constraints
    
    def _handle_chained_index(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """ChainedIndex: Multi-level object field access like obj.field1.field2"""
        if len(instr.args) < 1:
            return []
            
        params_index = instr.args[0]
        
        # Get the chained index parameters from the program's instruction_data
        if not hasattr(self.program, 'chained_index_params') or params_index >= len(self.program.chained_index_params):
            # Fallback: create a symbolic result
            result = z3.Const(f"chained_access_unknown", self.value_system.Value)
            return []
            
        chain_params = self.program.chained_index_params[params_index]
        source_reg = chain_params['root']
        dest_reg = chain_params['dest']
        path_components = chain_params['path_components']
        
        source_val = self.current_window.get_register(source_reg)
        
        # For multi-level access like input.user.age, we need to:
        # 1. Start with the root object (input)
        # 2. Access each field in sequence (user, then age)
        
        current_val = source_val
        constraints: List[z3.ExprRef] = []

        # Process each path component
        for idx, component in enumerate(path_components):
            if 'Literal' in component:
                literal_idx = component['Literal']
                if literal_idx < len(self.program.literals):
                    field_name = self.program.literals[literal_idx]

                    # The current value must be an object to access a field by name
                    constraints.append(self.value_system.is_object(current_val))

                    if isinstance(field_name, str) and self.converter is not None:
                        self.converter.record_key_literal(field_name, self.current_branch_rule)

                    # Create object_get for this field access
                    field_symbol = z3.StringVal(field_name)
                    next_val = self.value_system.object_get(current_val, field_symbol)

                    # Add constraint that the field exists
                    constraints.append(
                        self.value_system.object_has_key(current_val, field_symbol)
                    )

                    # Enforce that the retrieved value is defined
                    constraints.append(
                        z3.Not(self.value_system.is_undefined(next_val))
                    )

                    # Update current value for next iteration
                    current_val = next_val
                else:
                    # Literal index is out of bounds; fall back to an unconstrained value
                    current_val = z3.Const(
                        f"chained_access_literal_{dest_reg}_{idx}_{literal_idx}",
                        self.value_system.Value
                    )
            else:
                # Unsupported component type; fall back to an unconstrained value
                current_val = z3.Const(
                    f"chained_access_unknown_component_{dest_reg}_{idx}",
                    self.value_system.Value
                )

        self.current_window.set_register(dest_reg, current_val)
        return constraints
    
    def _handle_gt(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Gt: Greater than comparison - requires typed mode"""
        raise NotImplementedError(
            "Gt instruction requires typed conversion mode. "
            "Generic Value-based comparison is no longer supported. "
            "Ensure type inference is enabled and numeric types can be resolved."
        )
    
    def _handle_lt(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Lt: Less than comparison - requires typed mode"""
        raise NotImplementedError(
            "Lt instruction requires typed conversion mode. "
            "Generic Value-based comparison is no longer supported. "
            "Ensure type inference is enabled and numeric types can be resolved."
        )

# ==============================================================================
# Main RVM to Z3 Converter
# ==============================================================================

class RealRVMToZ3Converter:
    """Real RVM to Z3 converter using JSON programs from regorus compiler"""
    
    def __init__(self):
        self.value_system: Optional[Z3ValueSystem] = None
        self.solver: z3.Solver = z3.Solver()
        self.program: Optional[RVMProgram] = None
        self.handler: Optional[RVMInstructionHandler] = None
        self.register_windows: Dict[str, RegisterWindow] = {}
        self.cover_targets: List[SpanTarget] = []
        self._span_targets_by_instruction: Dict[int, List[SpanTarget]] = {}
        self._span_hit_exprs: Dict[SpanTarget, List[z3.BoolRef]] = {}
        self._span_hit_flags: Dict[SpanTarget, z3.BoolRef] = {}

        # Cached rule metadata
        self._boolean_rule_cache = {}

        # Key tracking for object reasoning
        self._global_key_literals = set()
        self._rule_key_literals = {}
        self._key_constraint_asserted = False
        
        # Key universe gathered from schema + instructions + literals
        # Used for pattern-based optimization of quantifiers
        self._key_universe: Set[str] = set()

        # Entrypoint outcome requirements
        self.entrypoint_requirement = "any"
        self._entrypoint_requirement_applied = False

        # Track whether any branch in a rule fired
        self._rule_branch_activity = {}

        # Static type inference integration
        self.type_inference_engine: Optional[TypeInferenceEngine] = None
        self.rule_type_info: Dict[int, RuleInferenceResult] = {}
        self._typing_enabled = False
        self._rule_register_type_cache: Dict[int, Dict[int, RegorusType]] = {}

        # Typed-only conversion artifacts
        self._typed_entrypoint_expr: Optional[z3.ExprRef] = None
        self._typed_entrypoint_type: Optional[RegorusType] = None
        self.typed_rule_registers: Dict[int, Dict[int, z3.ExprRef]] = {}
        self._typed_input_root: Optional[TypedObjectValue] = None
        self._typed_object_result_sort: z3.SortRef = z3.DeclareSort(
            f"TypedObjectResult_{id(self)}"
        )
        self._typed_object_placeholders: Dict[str, TypedObjectValue] = {}
        self._typed_set_result_sort: z3.SortRef = z3.DeclareSort(
            f"TypedSetResult_{id(self)}"
        )
        self._typed_set_placeholders: Dict[str, TypedSetValue] = {}
        self._typed_set_symbol_counter: int = 0
        self._typed_set_size_counter: int = 0
        self._typed_array_result_sort: z3.SortRef = z3.DeclareSort(
            f"TypedArrayResult_{id(self)}"
        )
        self._typed_array_placeholders: Dict[str, TypedArrayValue] = {}
        self._typed_array_symbol_counter: int = 0
        self._typed_array_length_counter: int = 0
        self._typed_int_symbol_counter: int = 0
        self._typed_unknown_sort: z3.SortRef = z3.DeclareSort(
            f"TypedUnknown_{id(self)}"
        )

        # Typed collection tracking for constraint finalization
        self._tracked_typed_sets: Dict[int, TypedSetValue] = {}

        # Dynamic expression candidate tracking
        self._dynamic_candidate_bindings: Dict[str, List[CandidateBinding]] = {}
        self._pending_set_add_expansions: List[Tuple[TypedSetValue, Optional[z3.ExprRef], Optional[z3.ExprRef]]] = []

        # Schema hint tracking for model generation
        self._schema_hint_counters: Dict[str, int] = {}
        self._schema_hint_metadata: Dict[str, Dict[str, Any]] = {}

        # Track when typed collection constraints need refreshing
        self._typed_collections_finalized: bool = False

    def load_rvm_program(self, rvm_file: str) -> RVMProgram:
        """Load RVM program from JSON file (real regorus format)"""
        with open(rvm_file, 'r') as f:
            data = json.load(f)
        
        # Parse real regorus JSON format
        sources = data.get('sources', [])
        source_names = [self._normalize_source_name(src.get('name', f"source_{idx}")) for idx, src in enumerate(sources)]
        source_contents = [src.get('content', '') for src in sources]

        rules = []
        for rule_info in data.get('rule_infos', []):
            rule = RVMRule(
                name=rule_info['name'],
                kind=rule_info['rule_type'],  # Complete, PartialSet, PartialObject
                is_function=rule_info.get('function_info') is not None,
                num_params=0,  # Would extract from function_info if present
                definitions=rule_info.get('definitions', [])
            )
            rules.append(rule)
        
        # Extract instructions and convert to our format
        instruction_spans = data.get('instruction_spans', [])

        instructions = []
        for idx, instr_data in enumerate(data.get('instructions', [])):
            # Each instruction is a dict with one key-value pair
            opcode = list(instr_data.keys())[0]
            args = instr_data[opcode]

            span_info = None
            if idx < len(instruction_spans):
                raw_span = instruction_spans[idx]
                if raw_span is not None:
                    span_info = dict(raw_span)
                    source_index = span_info.get('source_index')
                    if source_index is not None and 0 <= source_index < len(source_names):
                        span_info['source_name'] = source_names[source_index]
                    else:
                        span_info['source_name'] = None
                    if 'line' in span_info and span_info['line'] is not None:
                        span_info['line'] = int(span_info['line']) + 1
                    if 'column' in span_info and span_info['column'] is not None:
                        span_info['column'] = int(span_info['column']) + 1
            
            instruction = RVMInstruction(
                opcode=opcode,
                args=self._extract_instruction_args(opcode, args),
                span=span_info
            )
            instructions.append(instruction)
        
        program = RVMProgram(
            entrypoint=data.get('program_structure', {}).get('main_entry_point', 0),
            rules=rules,
            literals=data.get('literals', []),
            builtin_info_table=data.get('builtin_info_table', []),
            strings=[],  # Not directly available in this format
            source_names=source_names,
            source_contents=source_contents,
            instructions=instructions  # Add instructions to program
        )
        
        # Add instruction data for complex instructions
        instruction_data = data.get('instruction_data', {})
        program.chained_index_params = instruction_data.get('chained_index_params', [])
        program.object_create_params = instruction_data.get('object_create_params', [])
        program.set_create_params = instruction_data.get('set_create_params', [])
        program.loop_params = instruction_data.get('loop_params', [])
        program.comprehension_begin_params = instruction_data.get('comprehension_begin_params', [])
        program.builtin_call_params = instruction_data.get('builtin_call_params', [])
        
        self.program = program
        self.register_windows = {}
        self.typed_rule_registers = {}
        if self.value_system is not None:
            self.value_system.reset_tracked_objects()
        self.handler = None
        self._typed_entrypoint_expr = None
        self._typed_entrypoint_type = None
        self._typed_input_root = None
        # Clear span bookkeeping until targets are set
        self._span_targets_by_instruction = {}
        self._span_hit_exprs = {}
        self._span_hit_flags = {}
        self._global_key_literals = set()
        self._rule_key_literals = {}
        self._key_constraint_asserted = False
        self._entrypoint_requirement_applied = False
        self._rule_branch_activity = {}
        self._dynamic_candidate_bindings = {}
        self._typed_collections_finalized = False

        # If we already have a cached input schema (from a previous preparation
        # pass) ensure it stays attached so that type inference can take
        # advantage of it immediately.
        schema: Optional[Mapping[str, Any]] = getattr(self, "_input_schema", None)

        self._initialize_type_inference(schema=schema)
        return program

    def _initialize_type_inference(self, *, schema: Optional[Mapping[str, Any]] = None) -> None:
        """Run static type inference so we can emit concrete expressions."""
        self.type_inference_engine = None
        self.rule_type_info = {}
        self._typing_enabled = False
        self._rule_register_type_cache = {}

        if not self.program:
            if self.handler:
                self.handler.rule_type_info = {}
            return

        schema_mapping: Optional[Mapping[str, Any]]
        if schema is not None:
            schema_mapping = schema
        else:
            schema_mapping = getattr(self, "_input_schema", None)

        try:
            engine = TypeInferenceEngine(self.program, schema=schema_mapping)
            self.type_inference_engine = engine
            info: Dict[int, RuleInferenceResult] = {}
            for idx in range(len(self.program.rules)):
                try:
                    info[idx] = engine.infer_rule(idx)
                except Exception as rule_error:
                    print(f"Warning: Could not infer types for rule {idx}: {rule_error}")
            if info:
                self.rule_type_info = info
                self._typing_enabled = True
            if self.handler:
                self.handler.rule_type_info = dict(self.rule_type_info)
        except Exception as inference_error:
            print(f"Warning: Type inference disabled ({inference_error})")
            self.type_inference_engine = None
            self.rule_type_info = {}
            self._typing_enabled = False
            self._rule_register_type_cache = {}
            if self.handler:
                self.handler.rule_type_info = {}

    def _ensure_value_system(self) -> Z3ValueSystem:
        if self.value_system is None:
            self.value_system = Z3ValueSystem()
            self.solver = self.value_system.solver
        return self.value_system

    def _ensure_handler(self) -> RVMInstructionHandler:
        value_system = self._ensure_value_system()
        if self.program is None:
            raise ValueError("No RVM program loaded")
        if self.handler is None:
            self.handler = RVMInstructionHandler(value_system, self.program)
            self.handler.converter = self
        return self.handler

    def _get_rule_type_map(self, rule_index: int) -> Dict[int, RegorusType]:
        if not self._typing_enabled:
            return {}
        cached = self._rule_register_type_cache.get(rule_index)
        if cached is not None:
            return cached
        result = self.rule_type_info.get(rule_index)
        if result is None:
            mapping: Dict[int, RegorusType] = {}
        else:
            mapping = dict(result.register_types)
        self._rule_register_type_cache[rule_index] = mapping
        return mapping

    def record_key_literal(self, key: Any, rule_name: Optional[str] = None):
        """Record an observed object key literal for global and per-rule tracking."""
        if key is None:
            return
        key_str = str(key)
        if not key_str:
            return

        if self._global_key_literals is None:
            self._global_key_literals = set()
        self._global_key_literals.add(key_str)
        self._key_constraint_asserted = False

        if rule_name:
            if self._rule_key_literals is None:
                self._rule_key_literals = {}
            bucket = self._rule_key_literals.setdefault(rule_name, set())
            bucket.add(key_str)

    def get_rule_key_literals(self, rule_name: str) -> Set[str]:
        if not self._rule_key_literals:
            return set()
        return set(self._rule_key_literals.get(rule_name, set()))

    def get_global_key_literals(self) -> Set[str]:
        if not self._global_key_literals:
            return set()
        return set(self._global_key_literals)
    
    def _recreate_value_system_with_keys(self, key_universe: Set[str]):
        """Recreate Z3ValueSystem with key universe for pattern-based optimization.
        
        WARNING: This should only be called BEFORE any Z3 conversion begins,
        as it creates a new solver instance and discards all previous constraints.
        """
        # Create new value system with key universe
        new_value_system = Z3ValueSystem(key_universe=key_universe)
        
        # Replace the old value system
        self.value_system = new_value_system
        
        # Mark that we've recreated to avoid doing it again
        self._value_system_recreated = True

    def _gather_key_universe(self, schema: Optional[Dict] = None) -> Set[str]:
        """Gather comprehensive key universe from all sources before Z3 conversion.
        
        Collects keys from:
        1. Input schema (all property names recursively)
        2. IndexLiteral instructions in the program
        3. Keys of objects in the literal table
        
        Returns:
            Set of all string keys that may be used in the program
        """
        keys = set()
        
        # Source 1: Extract all keys from input schema
        if schema:
            keys.update(self._extract_schema_keys(schema))
            print(f"   Keys from schema: {len(keys)}")
        
        # Source 2: Extract keys from IndexLiteral instructions
        if self.program:
            instruction_keys = self._extract_keys_from_instructions()
            keys.update(instruction_keys)
            print(f"   Keys from instructions: {len(instruction_keys)}")
        
        # Source 3: Extract keys from object literals in the literal table
        if self.program:
            literal_keys = self._extract_keys_from_literals()
            keys.update(literal_keys)
            print(f"   Keys from literals: {len(literal_keys)}")
        
        return keys
    
    def _extract_schema_keys(self, schema: Dict, depth: int = 0) -> Set[str]:
        """Recursively extract all property names from a JSON schema."""
        if depth > 20:  # Prevent infinite recursion
            return set()
        
        keys = set()
        
        # Extract keys from properties
        if 'properties' in schema:
            properties = schema['properties']
            keys.update(properties.keys())
            
            # Recurse into nested schemas
            for prop_name, prop_schema in properties.items():
                if isinstance(prop_schema, dict):
                    keys.update(self._extract_schema_keys(prop_schema, depth + 1))
        
        # Extract from array items
        if 'items' in schema:
            items_schema = schema['items']
            if isinstance(items_schema, dict):
                keys.update(self._extract_schema_keys(items_schema, depth + 1))
        
        # Extract from additionalProperties if it's a schema
        if 'additionalProperties' in schema:
            additional = schema['additionalProperties']
            if isinstance(additional, dict):
                keys.update(self._extract_schema_keys(additional, depth + 1))
        
        # Extract from patternProperties
        if 'patternProperties' in schema:
            for pattern_schema in schema['patternProperties'].values():
                if isinstance(pattern_schema, dict):
                    keys.update(self._extract_schema_keys(pattern_schema, depth + 1))
        
        # Extract from allOf, anyOf, oneOf
        for combiner in ['allOf', 'anyOf', 'oneOf']:
            if combiner in schema:
                for sub_schema in schema[combiner]:
                    if isinstance(sub_schema, dict):
                        keys.update(self._extract_schema_keys(sub_schema, depth + 1))
        
        # Extract from not
        if 'not' in schema and isinstance(schema['not'], dict):
            keys.update(self._extract_schema_keys(schema['not'], depth + 1))
        
        return keys
    
    def _extract_keys_from_instructions(self) -> Set[str]:
        """Extract string keys from IndexLiteral instructions in the program."""
        keys = set()
        
        if not self.program or not self.program.instructions:
            return keys
        
        for instruction in self.program.instructions:
            if instruction.opcode == 'IndexLiteral':
                # IndexLiteral has args: {"container": reg, "dest": reg, "literal_idx": idx}
                args = instruction.args
                if isinstance(args, dict) and 'literal_idx' in args:
                    literal_idx = args['literal_idx']
                    if 0 <= literal_idx < len(self.program.literals):
                        literal_value = self.program.literals[literal_idx]
                        if isinstance(literal_value, str):
                            keys.add(literal_value)
        
        return keys
    
    def _extract_keys_from_literals(self) -> Set[str]:
        """Extract keys from object literals in the literal table."""
        keys = set()
        
        if not self.program or not self.program.literals:
            return keys
        
        for literal in self.program.literals:
            if isinstance(literal, dict):
                # Extract all keys from this object literal
                keys.update(self._extract_keys_from_object_literal(literal))
        
        return keys
    
    def _extract_keys_from_object_literal(self, obj: Any, depth: int = 0) -> Set[str]:
        """Recursively extract keys from an object literal."""
        if depth > 10 or not isinstance(obj, dict):
            return set()
        
        keys = set(obj.keys())
        
        # Recurse into nested objects
        for value in obj.values():
            if isinstance(value, dict):
                keys.update(self._extract_keys_from_object_literal(value, depth + 1))
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        keys.update(self._extract_keys_from_object_literal(item, depth + 1))
        
        return keys

    def _get_or_create_rule_window(self, rule: RVMRule) -> RegisterWindow:
        window = self.register_windows.get(rule.name)
        if window is None:
            value_system = self._ensure_value_system()
            if not self.program:
                register_types = {}
            else:
                try:
                    rule_index = self.program.rules.index(rule)
                except ValueError:
                    rule_index = -1
                register_types = self._get_rule_type_map(rule_index) if rule_index >= 0 else {}
            window = RegisterWindow(rule.name, 0, value_system, register_types)
            self.register_windows[rule.name] = window
        return window

    def get_rule_result_register_by_index(self, rule_index: int) -> z3.ExprRef:
        if not self.program:
            raise ValueError("No RVM program loaded")
        if rule_index < 0 or rule_index >= len(self.program.rules):
            raise IndexError(f"Rule index {rule_index} out of range")

        typed_regs = self.typed_rule_registers.get(rule_index)
        if typed_regs and 0 in typed_regs:
            return typed_regs[0]

        rule = self.program.rules[rule_index]
        window = self._get_or_create_rule_window(rule)
        return window.get_register(0)

    def get_rule_result_typed_by_index(self, rule_index: int) -> Optional[z3.ExprRef]:
        if not self.program:
            return None
        if rule_index < 0 or rule_index >= len(self.program.rules):
            return None
        typed_regs = self.typed_rule_registers.get(rule_index)
        if typed_regs and 0 in typed_regs:
            return typed_regs[0]
        rule = self.program.rules[rule_index]
        window = self._get_or_create_rule_window(rule)
        return window.ensure_typed_register(0)

    def _evaluate_typed_register(
        self,
        window: RegisterWindow,
        reg_index: int,
        model: z3.ModelRef,
    ) -> Optional[Any]:
        typed_expr = window.ensure_typed_register(reg_index)
        if typed_expr is None:
            return None
        try:
            evaluated = model.eval(typed_expr, model_completion=True)
        except z3.Z3Exception:
            return None
        reg_type = window.get_register_type(reg_index)
        return self._coerce_model_value(evaluated, reg_type)

    def _coerce_model_value(self, value: z3.ExprRef, reg_type: Optional[RegorusType]) -> Optional[Any]:
        if reg_type is None:
            return None

        if isinstance(reg_type, PrimitiveType):
            if reg_type.kind is PrimitiveKind.STRING:
                if z3.is_string_value(value):
                    return value.as_string()
                return str(value)
            if reg_type.kind is PrimitiveKind.BOOL:
                return z3.is_true(value)
            if reg_type.kind is PrimitiveKind.NUMBER:
                return self._coerce_numeric_value(value)
            return None

        if isinstance(reg_type, NumberLiteral):
            return self._coerce_numeric_value(value)

        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                coerced = self._coerce_model_value(value, member)
                if coerced is not None:
                    return coerced
            return None

        return None

    def _coerce_numeric_value(self, value: z3.ExprRef) -> Optional[Any]:
        if z3.is_int_value(value):
            try:
                return value.as_long()
            except z3.Z3Exception:
                return int(str(value))
        if z3.is_rational_value(value):
            decimal = value.as_decimal(12)
            if decimal.endswith('?'):
                decimal = decimal[:-1]
            try:
                return float(decimal)
            except ValueError:
                return decimal
        try:
            return float(str(value))
        except ValueError:
            return str(value)

    def _reset_solver(self) -> None:
        if self.value_system is None:
            self.solver = z3.Solver()
        else:
            # Recreate value system to obtain a fresh solver
            self.value_system = Z3ValueSystem()
            self.solver = self.value_system.solver
            if self.program and self.handler:
                # Handler depends on value system; rebuild it
                self.handler = RVMInstructionHandler(self.value_system, self.program)
                self.handler.converter = self

    def _is_supported_typed_type(self, reg_type: RegorusType) -> bool:
        if reg_type is UNKNOWN:
            return True
        if isinstance(reg_type, PrimitiveType):
            return reg_type.kind in {PrimitiveKind.STRING, PrimitiveKind.BOOL, PrimitiveKind.NUMBER}
        if isinstance(reg_type, NumberLiteral):
            return True
        if isinstance(reg_type, UnionType):
            return all(self._is_supported_typed_type(member) for member in reg_type.members)
        if isinstance(reg_type, ObjectType):
            if reg_type.additional not in (None, UNKNOWN):
                return False
            return all(self._is_supported_typed_type(field.type) for field in reg_type.fields.values())
        if isinstance(reg_type, ArrayType):
            return self._is_supported_typed_type(reg_type.element_type)
        if isinstance(reg_type, SetType):
            return self._is_supported_typed_type(reg_type.element_type)
        return False

    def _can_use_typed_conversion(self) -> bool:
        if not self.program or not self._typing_enabled:
            return False

        allowed_opcodes = {
            "RuleInit",
            "RuleReturn",
            "Load",
            "Move",
            "CallRule",
            "Return",
            "LoadInput",
            "IndexLiteral",
            "Eq",
            "AssertCondition",
            "LoadBool",
            "ChainedIndex",
            "ObjectCreate",
            "ObjectSet",
            "SetCreate",
            "SetAdd",
            "SetContains",
            "BuiltinCall",
            "LoopStart",
            "LoopNext",
            "LoopEnd",
            "ComprehensionBegin",
            "ComprehensionYield",
            "ComprehensionEnd",
            "Not",
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Gt",
            "Ge",
            "Lt",
            "Le",
        }

        for instruction in self.program.instructions:
            if instruction.opcode not in allowed_opcodes:
                return False
            if instruction.opcode == "BuiltinCall":
                params_index = instruction.args[0] if instruction.args else None
                builtin_name, _ = self._get_builtin_call_metadata(params_index)
                if (builtin_name or "").lower() not in {"count"}:
                    return False

        for index, rule in enumerate(self.program.rules):
            rule_kind = (rule.kind or "").lower()
            if rule_kind not in {"complete", "partialset", "partialobject"}:
                return False
            register_types = self._get_rule_type_map(index)
            if register_types and not all(self._is_supported_typed_type(reg_type) for reg_type in register_types.values()):
                return False

        return True

    def _typed_fresh_symbol(self, rule: RVMRule, reg_index: int, reg_type: RegorusType) -> z3.ExprRef:
        base_name = f"{rule.name.replace('.', '_')}_r{reg_index}"

        if reg_type is None or reg_type is UNKNOWN or (
            isinstance(reg_type, RegorusType) and reg_type.is_unknown()
        ):
            return z3.Const(f"{base_name}_unknown", self._typed_unknown_sort)

        if isinstance(reg_type, PrimitiveType):
            if reg_type.kind is PrimitiveKind.STRING:
                return z3.String(base_name)
            if reg_type.kind is PrimitiveKind.BOOL:
                return z3.Bool(base_name)
            if reg_type.kind is PrimitiveKind.NUMBER:
                return z3.Real(base_name)
        if isinstance(reg_type, NumberLiteral):
            return z3.Real(base_name)
        if isinstance(reg_type, ArrayType):
            return z3.Const(base_name, self._typed_array_result_sort)
        if isinstance(reg_type, SetType):
            return z3.Const(base_name, self._typed_set_result_sort)
        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                return self._typed_fresh_symbol(rule, reg_index, member)
        return z3.Const(f"{base_name}_unknown", self._typed_unknown_sort)

    def _placeholder_for_typed_result(
        self,
        rule: RVMRule,
        branch_idx: int,
        value: Any,
        result_type: Optional[RegorusType],
    ) -> z3.ExprRef:
        base = f"{rule.name.replace('.', '_')}_branch_{branch_idx}_r0"

        if isinstance(value, z3.ExprRef):
            return value

        if isinstance(value, TypedObjectValue):
            placeholder = z3.Const(f"{base}_object", self._typed_object_result_sort)
            self._typed_object_placeholders[placeholder.decl().name()] = value
            return placeholder

        if isinstance(value, TypedSetValue):
            return self._ensure_typed_set_symbol(value)

        if isinstance(value, TypedArrayValue):
            return self._ensure_typed_array_symbol(value)

        if isinstance(value, bool):
            return z3.BoolVal(value)

        if isinstance(value, (int, float)):
            return z3.RealVal(str(value))

        if isinstance(value, str):
            return z3.StringVal(value)

        if result_type is not None and result_type is not UNKNOWN:
            try:
                return self._typed_fresh_symbol(rule, 0, result_type)
            except TypeError:
                pass

        fallback_placeholder = z3.Const(f"{base}_fallback", self._typed_object_result_sort)
        existing_value = self._typed_object_placeholders.get(fallback_placeholder.decl().name())
        if isinstance(value, TypedObjectValue):
            if existing_value is None:
                self._typed_object_placeholders[fallback_placeholder.decl().name()] = value
            return fallback_placeholder

        if isinstance(value, TypedArrayValue):
            array_placeholder = z3.Const(f"{base}_fallback_array", self._typed_array_result_sort)
            self._typed_array_placeholders[array_placeholder.decl().name()] = value
            return array_placeholder

        return fallback_placeholder

    def _literal_to_typed_expr(self, literal_value: Any, reg_type: Optional[RegorusType]) -> z3.ExprRef:
        if isinstance(literal_value, str):
            return z3.StringVal(literal_value)
        if isinstance(literal_value, bool):
            return z3.BoolVal(literal_value)
        if isinstance(literal_value, (int, float)):
            return z3.RealVal(str(literal_value))
        raise TypeError(f"Unsupported literal for typed conversion: {literal_value!r}")

    def _typed_sort_for_type(self, reg_type: Optional[RegorusType]) -> z3.SortRef:
        if reg_type is None or reg_type is UNKNOWN or (
            isinstance(reg_type, RegorusType) and reg_type.is_unknown()
        ):
            return self._typed_unknown_sort

        if isinstance(reg_type, PrimitiveType):
            if reg_type.kind is PrimitiveKind.STRING:
                return z3.StringSort()
            if reg_type.kind is PrimitiveKind.BOOL:
                return z3.BoolSort()
            if reg_type.kind is PrimitiveKind.NUMBER:
                return z3.RealSort()
        if isinstance(reg_type, NumberLiteral):
            return z3.RealSort()
        if isinstance(reg_type, SetType):
            return self._typed_set_result_sort
        if isinstance(reg_type, ArrayType):
            return self._typed_array_result_sort
        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                sort = self._typed_sort_for_type(member)
                if sort is not None:
                    return sort
        return self._typed_unknown_sort

    def _primitive_kind_from_type(self, reg_type: Optional[RegorusType]) -> Optional[PrimitiveKind]:
        if isinstance(reg_type, PrimitiveType):
            return reg_type.kind
        if isinstance(reg_type, NumberLiteral):
            return PrimitiveKind.NUMBER
        return None

    def _resolve_object_type(self, reg_type: Optional[RegorusType]) -> Optional[ObjectType]:
        if isinstance(reg_type, ObjectType):
            return reg_type
        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                resolved = self._resolve_object_type(member)
                if resolved is not None:
                    return resolved
        return None

    def _resolve_set_type(self, reg_type: Optional[RegorusType]) -> Optional[SetType]:
        if isinstance(reg_type, SetType):
            return reg_type
        if isinstance(reg_type, UnionType):
            for member in reg_type.members:
                resolved = self._resolve_set_type(member)
                if resolved is not None:
                    return resolved
        return None

    def _object_type_from_object_create_params(self, params: Mapping[str, Any]) -> Optional[ObjectType]:
        if not self.program:
            return None

        fields: Dict[str, ObjectField] = {}

        template_idx = params.get("template_literal_idx")
        if isinstance(template_idx, int) and 0 <= template_idx < len(self.program.literals):
            template_literal = self.program.literals[template_idx]
            if isinstance(template_literal, dict):
                for key, value in template_literal.items():
                    key_str = str(key)
                    field_type = UNKNOWN
                    if not (isinstance(value, str) and value == "<undefined>"):
                        try:
                            field_type = literal_type(value)
                        except Exception:
                            field_type = UNKNOWN
                    fields[key_str] = ObjectField(field_type, required=True)

        for entry in params.get("literal_key_fields") or []:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            key_idx, _value_reg = entry
            if not isinstance(key_idx, int):
                continue
            if 0 <= key_idx < len(self.program.literals):
                literal = self.program.literals[key_idx]
                if isinstance(literal, str) and literal not in fields:
                    fields[literal] = ObjectField(UNKNOWN, required=True)

        if not fields:
            return None

        return ObjectType(fields)

    def _regorus_type_from_schema(self, schema: Dict[str, Any]) -> Optional[RegorusType]:
        schema_type = schema.get('type')
        if isinstance(schema_type, list):
            if not schema_type:
                return None
            schema_type = schema_type[0]
        if schema_type == 'string':
            return PrimitiveType(PrimitiveKind.STRING)
        if schema_type == 'boolean':
            return PrimitiveType(PrimitiveKind.BOOL)
        if schema_type in ('number', 'integer'):
            return PrimitiveType(PrimitiveKind.NUMBER)
        if schema_type == 'array':
            items_schema = schema.get('items')
            element_type = self._regorus_type_from_schema(items_schema) if isinstance(items_schema, dict) else UNKNOWN
            return ArrayType(element_type or UNKNOWN)
        if schema_type == 'object' or 'properties' in schema or isinstance(schema.get('additionalProperties'), dict):
            properties = schema.get('properties', {})
            required_fields = set(schema.get('required', []))
            object_fields: Dict[str, ObjectField] = {}
            for field_name, field_schema in properties.items():
                field_type = self._regorus_type_from_schema(field_schema)
                if field_type is None:
                    field_type = UNKNOWN
                object_fields[field_name] = ObjectField(field_type, required=(field_name in required_fields))
            additional_schema = schema.get('additionalProperties')
            additional_type: Optional[RegorusType] = None
            if isinstance(additional_schema, dict):
                additional_type = self._regorus_type_from_schema(additional_schema) or UNKNOWN
            return ObjectType(object_fields, additional_type)
        return None

    def _typed_sort_for_schema(self, schema: Dict[str, Any]) -> z3.SortRef:
        schema_type = schema.get('type')
        if isinstance(schema_type, list):
            if not schema_type:
                schema_type = None
            else:
                schema_type = schema_type[0]
        if schema_type == 'string':
            return z3.StringSort()
        if schema_type == 'boolean':
            return z3.BoolSort()
        # Treat both number and integer as real to align with typed arithmetic handling
        return z3.RealSort()

    def _typed_schema_fresh_symbol(self, path: str, schema: Dict[str, Any]) -> z3.ExprRef:
        counter = getattr(self, '_typed_schema_symbol_counter', 0) + 1
        self._typed_schema_symbol_counter = counter
        sanitized_path = self._sanitize_span_name(path) or 'schema'
        sort = self._typed_sort_for_schema(schema)
        return z3.Const(f"schema_{sanitized_path}_{counter}", sort)

    def _schema_enum_literal(self, value: Any) -> z3.ExprRef:
        if isinstance(value, str):
            return z3.StringVal(value)
        if isinstance(value, bool):
            return z3.BoolVal(value)
        if isinstance(value, int):
            return z3.IntVal(value)
        if isinstance(value, float):
            return z3.RealVal(str(value))
        raise TypeError(f"Unsupported enum literal for typed schema constraints: {value!r}")

    def _get_schema_hints(self, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Extract x-z3 hint metadata from schema if present."""
        return schema.get('x-z3')

    def _get_or_create_hint_counter(self, counter_name: str, start_value: int = 1) -> int:
        """Get current value of a named counter and increment it."""
        if counter_name not in self._schema_hint_counters:
            self._schema_hint_counters[counter_name] = start_value
        current = self._schema_hint_counters[counter_name]
        self._schema_hint_counters[counter_name] = current + 1
        return current

    def _apply_template_hint(
        self,
        schema: Dict[str, Any],
        expr: z3.ExprRef,
        path: str,
        hints: Dict[str, Any],
    ) -> List[z3.BoolRef]:
        """Generate constraints for templated string generation."""
        constraints: List[z3.BoolRef] = []
        
        template = hints.get('template')
        if not template or not isinstance(template, str):
            return constraints
        
        # Parse template for {index} placeholder
        if '{index}' not in template:
            return constraints
        
        # Check if we're in an array context (path ends with [N])
        import re
        array_index_match = re.search(r'\[(\d+)\]$', path)
        
        if array_index_match:
            # Use the array index from the path
            array_index = int(array_index_match.group(1))
            start_value = hints.get('start', 1)
            index_value = start_value + array_index
        else:
            # Use global counter for non-array contexts
            counter_name = hints.get('counter', f"{path}_counter")
            start_value = hints.get('start', 1)
            index_value = self._get_or_create_hint_counter(counter_name, start_value)
        
        # Build the templated string: prefix + index + suffix
        parts = template.split('{index}')
        if len(parts) == 2:
            prefix, suffix = parts
            
            # Create integer symbol for the index
            index_symbol = z3.Int(f"{self._sanitize_span_name(path)}_idx")
            constraints.append(index_symbol == z3.IntVal(index_value))
            
            # Build: expr = Concat(prefix, IntToStr(index), suffix)
            index_str = z3.IntToStr(index_symbol)
            if prefix and suffix:
                templated = z3.Concat(z3.StringVal(prefix), index_str, z3.StringVal(suffix))
            elif prefix:
                templated = z3.Concat(z3.StringVal(prefix), index_str)
            elif suffix:
                templated = z3.Concat(index_str, z3.StringVal(suffix))
            else:
                templated = index_str
            
            constraints.append(expr == templated)
        
        return constraints

    def _apply_preferred_values_hint(
        self,
        schema: Dict[str, Any],
        expr: z3.ExprRef,
        path: str,
        hints: Dict[str, Any],
    ) -> List[z3.BoolRef]:
        """Generate soft preference constraints for preferred values."""
        constraints: List[z3.BoolRef] = []
        
        preferred_values = hints.get('preferredValues')
        if not preferred_values or not isinstance(preferred_values, list):
            return constraints
        
        # Create a disjunction: expr should be one of the preferred values
        # This is a hard constraint that expr must match at least one
        value_constraints: List[z3.BoolRef] = []
        for value in preferred_values:
            if isinstance(value, str):
                value_constraints.append(expr == z3.StringVal(value))
        
        if value_constraints:
            # At least one preferred value must match
            constraints.append(z3.Or(*value_constraints))
        
        return constraints

    def _ensure_schema_typed_field(
        self,
        typed_obj: TypedObjectValue,
        field_name: str,
        schema: Dict[str, Any],
        path: str,
    ) -> Union[z3.ExprRef, TypedObjectValue, TypedArrayValue]:
        existing = typed_obj.fields.get(field_name)
        schema_type = schema.get('type')
        if isinstance(schema_type, list):
            schema_type = schema_type[0] if schema_type else None

        if schema_type == 'object' or 'properties' in schema:
            object_type = self._regorus_type_from_schema(schema)
            def build_subobject(_: str) -> TypedObjectValue:
                return TypedObjectValue(f"{typed_obj.name}_{self._sanitize_span_name(field_name) or 'obj'}")

            sub = typed_obj.ensure_subobject(field_name, build_subobject)
            if object_type is not None:
                typed_obj.field_types[field_name] = object_type
                if isinstance(object_type, ObjectType):
                    self._populate_typed_object_field_types(sub, object_type)
            return sub

        if schema_type == 'array':
            array_type = self._regorus_type_from_schema(schema)
            if isinstance(existing, TypedArrayValue):
                typed_array = existing
            else:
                array_name = f"{typed_obj.name}_{self._sanitize_span_name(field_name) or 'array'}"
                typed_array = TypedArrayValue(array_name)
                if isinstance(array_type, ArrayType):
                    typed_array.element_type = array_type.element_type
                typed_array.parent_object = typed_obj
                typed_obj.set_field_value(field_name, typed_array, array_type)
            return typed_array

        if isinstance(existing, TypedObjectValue):
            return existing

        if existing is None:
            expr = self._typed_schema_fresh_symbol(path, schema)
            field_type = self._regorus_type_from_schema(schema)
            typed_obj.set_field_expr(field_name, expr, field_type)
            return expr

        return existing

    def _build_schema_constraints_typed(
        self,
        schema: Dict[str, Any],
        typed_value: Union[TypedObjectValue, z3.ExprRef],
        *,
        path: str,
        depth: int = 0,
    ) -> List[z3.ExprRef]:
        if depth > 32:
            return []

        constraints: List[z3.ExprRef] = []

        if 'allOf' in schema:
            for sub_schema in schema['allOf']:
                constraints.extend(
                    self._build_schema_constraints_typed(sub_schema, typed_value, path=path, depth=depth + 1)
                )
            return constraints

        if 'oneOf' in schema or 'anyOf' in schema:
            key = 'oneOf' if 'oneOf' in schema else 'anyOf'
            option_constraints: List[z3.ExprRef] = []
            for sub_schema in schema.get(key, []):
                sub = self._build_schema_constraints_typed(sub_schema, typed_value, path=path, depth=depth + 1)
                if sub:
                    option_constraints.append(z3.And(*sub))
            if option_constraints:
                constraints.append(z3.Or(*option_constraints))
            return constraints

        if isinstance(typed_value, TypedObjectValue):
            schema_type = schema.get('type')
            if isinstance(schema_type, list):
                schema_type = schema_type[0] if schema_type else None

            if schema_type not in (None, 'object') and 'properties' not in schema:
                # Leaf schema applied to object reference – create expression to represent value
                expr = self._typed_schema_fresh_symbol(path, schema)
                typed_value.set_field_expr('__self__', expr, self._regorus_type_from_schema(schema))
                constraints.extend(self._build_schema_constraints_typed(schema, expr, path=path, depth=depth + 1))
                return constraints

            properties = schema.get('properties', {})
            required_fields = schema.get('required', [])

            for field in required_fields:
                field_schema = properties.get(field, {})
                sub_path = f"{path}.{field}" if path else field
                self._ensure_schema_typed_field(typed_value, field, field_schema, sub_path)

            for field_name, field_schema in properties.items():
                sub_path = f"{path}.{field_name}" if path else field_name
                field_value = self._ensure_schema_typed_field(typed_value, field_name, field_schema, sub_path)
                constraints.extend(
                    self._build_schema_constraints_typed(field_schema, field_value, path=sub_path, depth=depth + 1)
                )

            return constraints

        schema_type = schema.get('type')
        if isinstance(schema_type, list) and schema_type:
            disjuncts: List[z3.ExprRef] = []
            for t in schema_type:
                sub_schema = dict(schema)
                sub_schema['type'] = t
                sub_constraints = self._build_schema_constraints_typed(sub_schema, typed_value, path=path, depth=depth + 1)
                if sub_constraints:
                    disjuncts.append(z3.And(*sub_constraints))
            if disjuncts:
                constraints.append(z3.Or(*disjuncts))
            return constraints

        if isinstance(typed_value, TypedArrayValue):
            constraints.extend(
                self._build_schema_array_constraints_typed(schema, typed_value, path=path, depth=depth + 1)
            )
            return constraints

        if isinstance(typed_value, z3.ExprRef):
            constraints.extend(self._build_schema_leaf_constraints_typed(schema, typed_value, path))

        return constraints

    def _build_schema_leaf_constraints_typed(
        self,
        schema: Dict[str, Any],
        expr: z3.ExprRef,
        path: str,
    ) -> List[z3.ExprRef]:
        schema_type = schema.get('type')
        if isinstance(schema_type, list):
            schema_type = schema_type[0] if schema_type else None

        constraints: List[z3.ExprRef] = []

        if schema_type in ('number', 'integer') or any(k in schema for k in ('minimum', 'exclusiveMinimum', 'maximum', 'exclusiveMaximum')):
            expr_real = self._coerce_expr_to_real(expr)
            minimum = schema.get('minimum')
            if minimum is not None:
                constraints.append(expr_real >= z3.RealVal(str(minimum)))
            exclusive_minimum = schema.get('exclusiveMinimum')
            if exclusive_minimum is not None:
                constraints.append(expr_real > z3.RealVal(str(exclusive_minimum)))
            maximum = schema.get('maximum')
            if maximum is not None:
                constraints.append(expr_real <= z3.RealVal(str(maximum)))
            exclusive_maximum = schema.get('exclusiveMaximum')
            if exclusive_maximum is not None:
                constraints.append(expr_real < z3.RealVal(str(exclusive_maximum)))

        enum_values = schema.get('enum')
        if enum_values:
            enum_constraints: List[z3.BoolRef] = []
            for value in enum_values:
                enum_literal = self._schema_enum_literal(value)
                if enum_literal.sort().kind() != expr.sort().kind():
                    if enum_literal.sort().kind() == z3.Z3_INT_SORT and expr.sort().kind() == z3.Z3_REAL_SORT:
                        enum_literal = z3.ToReal(enum_literal)
                    elif enum_literal.sort().kind() == z3.Z3_REAL_SORT and expr.sort().kind() == z3.Z3_INT_SORT:
                        enum_literal = z3.ToInt(enum_literal)
                enum_constraints.append(expr == enum_literal)
            if enum_constraints:
                constraints.append(z3.Or(*enum_constraints))

        if schema_type == 'string':
            min_length = schema.get('minLength')
            if min_length is not None:
                constraints.append(z3.Length(expr) >= z3.IntVal(min_length))
            max_length = schema.get('maxLength')
            if max_length is not None:
                constraints.append(z3.Length(expr) <= z3.IntVal(max_length))
            
            # Apply x-z3 hints for string generation
            hints = self._get_schema_hints(schema)
            if hints:
                # Try template first
                if 'template' in hints:
                    template_constraints = self._apply_template_hint(schema, expr, path, hints)
                    constraints.extend(template_constraints)
                # Otherwise use preferredValues
                elif 'preferredValues' in hints:
                    preferred_constraints = self._apply_preferred_values_hint(schema, expr, path, hints)
                    constraints.extend(preferred_constraints)

        if schema_type == 'boolean':
            constraints.append(z3.Or(expr == z3.BoolVal(True), expr == z3.BoolVal(False)))

        return constraints

    def _build_schema_array_constraints_typed(
        self,
        schema: Dict[str, Any],
        typed_array: TypedArrayValue,
        *,
        path: str,
        depth: int,
    ) -> List[z3.ExprRef]:
        constraints: List[z3.ExprRef] = []

        sanitized_path = self._sanitize_span_name(path) or "array"

        def length_allocator(_: str) -> z3.ArithRef:
            return z3.Int(f"{sanitized_path}_len")

        length_symbol = typed_array.ensure_length_symbol(length_allocator)

        min_items = schema.get('minItems')
        if min_items is not None:
            constraints.append(length_symbol >= z3.IntVal(min_items))

        max_items = schema.get('maxItems')
        if max_items is not None:
            constraints.append(length_symbol <= z3.IntVal(max_items))

        items_schema = schema.get('items')
        if isinstance(items_schema, dict):
            default_bound = getattr(self, '_typed_schema_array_default_bound', 6)
            if not hasattr(self, '_typed_schema_array_default_bound'):
                self._typed_schema_array_default_bound = default_bound

            # Limit dynamic elements to something consistent with solver hints.
            # Prefer schema-provided bounds; otherwise fall back to a small constant
            # so we don't explode the search space while still allowing at least
            # one element to be materialized.
            if max_items is not None:
                iteration_bound = max_items
            elif min_items is not None and min_items > 0:
                iteration_bound = max(min_items, default_bound)
            else:
                iteration_bound = default_bound

            if iteration_bound <= 0:
                iteration_bound = default_bound

            element_values: List[Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue]] = []
            element_bindings: List[Optional[CandidateBinding]] = []
            element_index_map: Dict[int, int] = {}
            for idx in range(iteration_bound):
                element_value = typed_array.ensure_element(
                    idx,
                    lambda element_index: self._create_schema_array_element(
                        typed_array,
                        items_schema,
                        path,
                        element_index,
                    ),
                )
                element_values.append(element_value)
                element_index_map[id(element_value)] = idx
                binding: Optional[CandidateBinding] = None
                if isinstance(element_value, z3.ExprRef):
                    binding = CandidateBinding(
                        expr=element_value,
                        owner=typed_array.parent_object,
                        index=idx,
                    )
                element_bindings.append(binding)
                
                sub_path = f"{path}[{idx}]"
                element_constraints = self._build_schema_constraints_typed(
                    items_schema,
                    element_value,
                    path=sub_path,
                    depth=depth + 1,
                )
                if element_constraints:
                    idx_val = z3.IntVal(idx)
                    idx_condition = z3.And(idx_val >= 0, idx_val < length_symbol)
                    for sub_constraint in element_constraints:
                        constraints.append(z3.Implies(idx_condition, sub_constraint))
            
            # Add uniqueItems constraint if specified
            if schema.get('uniqueItems') is True and iteration_bound > 1:
                for i in range(iteration_bound):
                    for j in range(i + 1, iteration_bound):
                        elem_i = element_values[i]
                        elem_j = element_values[j]

                        if isinstance(elem_i, z3.ExprRef) and isinstance(elem_j, z3.ExprRef):
                            idx_i = z3.IntVal(i)
                            idx_j = z3.IntVal(j)
                            both_in_bounds = z3.And(
                                idx_i >= 0, idx_i < length_symbol,
                                idx_j >= 0, idx_j < length_symbol,
                                length_symbol >= z3.IntVal(j + 1),
                            )
                            constraints.append(z3.Implies(both_in_bounds, elem_i != elem_j))

            # Ensure any dynamically accessed array entries correspond to one of the
            # concrete element slots materialized for the schema. This links values
            # observed in loops (e.g. protocols[_]) back to the actual array model.
            dynamic_entries = list(typed_array.dynamic_elements.items())
            if dynamic_entries and element_values:
                for dyn_key, dyn_value in dynamic_entries:
                    # Only enforce equality for plain Z3 expressions; complex typed
                    # objects/arrays will be handled via recursive constraints.
                    if not isinstance(dyn_value, z3.ExprRef):
                        continue

                    candidates: List[z3.ExprRef] = []
                    bindings: List[CandidateBinding] = []
                    for concrete, binding in zip(element_values, element_bindings):
                        if isinstance(concrete, z3.ExprRef) and concrete.sort() == dyn_value.sort():
                            candidates.append(concrete)
                            if binding is not None:
                                bindings.append(binding)

                    if candidates:
                        constraints.append(z3.Or(*(dyn_value == candidate for candidate in candidates)))
                        self._register_candidate_bindings(dyn_value, bindings)

            # Propagate concrete element metadata to dynamic placeholders so later
            # object field accesses can enumerate viable candidates.
            if element_values:
                object_candidates = [value for value in element_values if isinstance(value, TypedObjectValue)]
                array_candidates = [value for value in element_values if isinstance(value, TypedArrayValue)]

                for dyn_value in typed_array.dynamic_elements.values():
                    if isinstance(dyn_value, TypedObjectValue) and object_candidates:
                        existing_ids = {id(candidate) for candidate in getattr(dyn_value, "dynamic_candidates", [])}
                        for candidate in object_candidates:
                            if id(candidate) not in existing_ids:
                                dyn_value.dynamic_candidates.append(candidate)
                                existing_ids.add(id(candidate))
                        if typed_array not in dyn_value.candidate_source_arrays:
                            dyn_value.candidate_source_arrays.append(typed_array)

                        # Register bindings for previously unresolved field expressions
                        for field_name, field_value in dyn_value.fields.items():
                            if not isinstance(field_value, z3.ExprRef):
                                if isinstance(field_value, TypedArrayValue) and field_value.dynamic_elements:
                                    candidate_arrays: List[Tuple[TypedObjectValue, TypedArrayValue]] = []
                                    for candidate in object_candidates:
                                        candidate_array = candidate.fields.get(field_name)
                                        if isinstance(candidate_array, TypedArrayValue):
                                            candidate_arrays.append((candidate, candidate_array))
                                    if candidate_arrays:
                                        for dyn_expr in field_value.dynamic_elements.values():
                                            if not isinstance(dyn_expr, z3.ExprRef):
                                                continue
                                            bindings_for_expr: List[CandidateBinding] = []
                                            for candidate_obj, candidate_array in candidate_arrays:
                                                for idx, concrete in candidate_array.elements.items():
                                                    if isinstance(concrete, z3.ExprRef) and concrete.sort() == dyn_expr.sort():
                                                        bindings_for_expr.append(
                                                            CandidateBinding(expr=concrete, owner=candidate_obj, index=idx)
                                                        )
                                            if bindings_for_expr:
                                                self._register_candidate_bindings(dyn_expr, bindings_for_expr)
                                continue
                            candidate_fields: List[CandidateBinding] = []
                            for candidate in object_candidates:
                                candidate_field = candidate.fields.get(field_name)
                                if isinstance(candidate_field, z3.ExprRef) and candidate_field.sort() == field_value.sort():
                                    candidate_index = element_index_map.get(id(candidate))
                                    candidate_fields.append(
                                        CandidateBinding(expr=candidate_field, owner=candidate, index=candidate_index)
                                    )
                            if candidate_fields:
                                self._register_candidate_bindings(field_value, candidate_fields)
                    elif isinstance(dyn_value, TypedArrayValue) and array_candidates:
                        existing_ids = {id(candidate) for candidate in getattr(dyn_value, "dynamic_candidates", [])}
                        for candidate in array_candidates:
                            if id(candidate) not in existing_ids:
                                dyn_value.dynamic_candidates.append(candidate)

        return constraints

    def _create_schema_array_element(
        self,
        typed_array: TypedArrayValue,
        item_schema: Dict[str, Any],
        path: str,
        index: int,
    ) -> Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue]:
        element_type = item_schema.get('type')
        if isinstance(element_type, list):
            element_type = element_type[0] if element_type else None

        element_path = f"{path}[{index}]"

        if element_type == 'object' or 'properties' in item_schema:
            element_name = f"{typed_array.name}_{index}_obj"
            typed_element = TypedObjectValue(element_name)
            object_type = self._regorus_type_from_schema(item_schema)
            if isinstance(object_type, ObjectType):
                self._populate_typed_object_field_types(typed_element, object_type)
            return typed_element

        if element_type == 'array':
            element_name = f"{typed_array.name}_{index}_array"
            typed_element = TypedArrayValue(element_name)
            array_type = self._regorus_type_from_schema(item_schema)
            if isinstance(array_type, ArrayType):
                typed_element.element_type = array_type.element_type
            return typed_element

        return self._typed_schema_fresh_symbol(element_path, item_schema)

    def _typed_object_field_symbol(
        self,
        rule: RVMRule,
        container_reg: int,
        field_key: str,
        field_type: Optional[RegorusType],
    ) -> z3.ExprRef:
        sanitized_key = self._sanitize_span_name(field_key) or "field"
        base_name = f"{rule.name.replace('.', '_')}_r{container_reg}_{sanitized_key}"
        sort = self._typed_sort_for_type(field_type)
        return z3.Const(base_name, sort)

    def _typed_object_placeholder_symbol(
        self,
        typed_obj: TypedObjectValue,
        field_key: str,
        field_type: Optional[RegorusType],
    ) -> z3.ExprRef:
        sanitized_key = self._sanitize_span_name(field_key) or "field"
        base_name = f"{typed_obj.name}_{sanitized_key}"
        sort = self._typed_sort_for_type(field_type)
        return z3.Const(base_name, sort)

    def _typed_array_dynamic_element_symbol(
        self,
        typed_array: TypedArrayValue,
        key_label: str,
        element_type: Optional[RegorusType],
    ) -> z3.ExprRef:
        sanitized = self._sanitize_span_name(f"{typed_array.name}_{key_label}") or "array_elem"
        sort = self._typed_sort_for_type(element_type)
        return z3.Const(sanitized, sort)

    def _register_typed_set(self, typed_set: TypedSetValue) -> None:
        self._tracked_typed_sets[id(typed_set)] = typed_set

    def _resolve_typed_set_from_value(self, value: Any) -> Optional[TypedSetValue]:
        """Attempt to recover the typed set backing a Z3 expression or placeholder."""
        if isinstance(value, TypedSetValue):
            return value

        if isinstance(value, z3.ExprRef):
            seen: Set[z3.ExprRef] = set()
            candidates: List[TypedSetValue] = []
            stack: List[z3.ExprRef] = [value]

            while stack:
                expr = stack.pop()
                if expr in seen:
                    continue
                seen.add(expr)

                if z3.is_const(expr):
                    placeholder = self._typed_set_placeholders.get(expr.decl().name()) if self._typed_set_placeholders else None
                    if isinstance(placeholder, TypedSetValue):
                        candidates.append(placeholder)
                        continue

                for idx in range(expr.num_args()):
                    stack.append(expr.arg(idx))

            if not candidates:
                return None

            candidates.sort(key=lambda ts: len(ts.elements), reverse=True)
            return candidates[0]

        return None

    def _register_candidate_bindings(
        self,
        dynamic_expr: Optional[z3.ExprRef],
        bindings: Iterable[CandidateBinding],
    ) -> None:
        if dynamic_expr is None or not isinstance(dynamic_expr, z3.ExprRef):
            return
        if not z3.is_const(dynamic_expr):
            return

        key = dynamic_expr.decl().name()
        existing = self._dynamic_candidate_bindings.setdefault(key, [])
        for binding in bindings:
            if any(
                b.expr is binding.expr and b.owner is binding.owner and b.index == binding.index
                for b in existing
            ):
                continue
            existing.append(binding)

    def _get_candidate_bindings(self, dynamic_expr: Optional[z3.ExprRef]) -> List[CandidateBinding]:
        if dynamic_expr is None or not isinstance(dynamic_expr, z3.ExprRef):
            return []
        if not z3.is_const(dynamic_expr):
            return []
        return list(self._dynamic_candidate_bindings.get(dynamic_expr.decl().name(), []))

    def _enumerate_array_candidates(self, typed_array: Optional[TypedArrayValue]) -> List[CandidateBinding]:
        if typed_array is None:
            return []

        results: List[CandidateBinding] = []
        seen: Set[Tuple[int, Optional[int], Optional[int]]] = set()

        def _add(element: Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue], owner: Optional[TypedObjectValue], index: Optional[int]) -> None:
            key = (id(element), id(owner) if owner is not None else None, index)
            if key in seen:
                return
            seen.add(key)
            results.append(CandidateBinding(expr=element, owner=owner, index=index))

        owner = getattr(typed_array, "parent_object", None)
        for index, element in sorted(typed_array.elements.items()):
            _add(element, owner, index)

        for candidate_array in getattr(typed_array, "dynamic_candidates", []) or []:
            candidate_owner = getattr(candidate_array, "parent_object", None)
            for index, element in sorted(candidate_array.elements.items()):
                _add(element, candidate_owner, index)

        return results

    def _collect_candidate_exprs(self, expr: Optional[z3.ExprRef]) -> List[z3.ExprRef]:
        if expr is None or not isinstance(expr, z3.ExprRef):
            return []

        collected: List[z3.ExprRef] = []
        visited: Set[int] = set()

        def _visit(node: z3.ExprRef) -> None:
            node_id = id(node.as_ast())
            if node_id in visited:
                return
            visited.add(node_id)

            if z3.is_const(node) and node.decl().name() in self._dynamic_candidate_bindings:
                collected.append(node)
                return

            for idx in range(node.num_args()):
                child = node.arg(idx)
                if isinstance(child, z3.ExprRef):
                    _visit(child)

        _visit(expr)
        return collected

    def _expand_set_add_candidates(
        self,
        typed_set: TypedSetValue,
        guard_expr: Optional[z3.ExprRef],
        element_expr: Optional[z3.ExprRef],
        *,
        allow_queue: bool = True,
    ) -> bool:
        if not hasattr(self, "_debug_set_add_expansions"):
            self._debug_set_add_expansions: List[Dict[str, Any]] = []
        dynamic_exprs: List[z3.ExprRef] = []

        if element_expr is not None:
            dynamic_exprs.extend(self._collect_candidate_exprs(element_expr))

        if guard_expr is not None:
            dynamic_exprs.extend(self._collect_candidate_exprs(guard_expr))

        if not dynamic_exprs:
            if allow_queue:
                if not any(entry[0] is typed_set and entry[1] is guard_expr and entry[2] is element_expr for entry in self._pending_set_add_expansions):
                    self._pending_set_add_expansions.append((typed_set, guard_expr, element_expr))
            return False

        unique_exprs: List[z3.ExprRef] = []
        seen_ids: Set[int] = set()
        for expr in dynamic_exprs:
            expr_id = id(expr.as_ast())
            if expr_id not in seen_ids:
                unique_exprs.append(expr)
                seen_ids.add(expr_id)

        candidate_map: Dict[z3.ExprRef, List[CandidateBinding]] = {}
        for expr in unique_exprs:
            candidates = [binding for binding in self._get_candidate_bindings(expr) if isinstance(binding.expr, z3.ExprRef)]
            if not candidates:
                if allow_queue:
                    if not any(entry[0] is typed_set and entry[1] is guard_expr and entry[2] is element_expr for entry in self._pending_set_add_expansions):
                        self._pending_set_add_expansions.append((typed_set, guard_expr, element_expr))
                return False
            candidate_map[expr] = candidates

        ordered_exprs: List[z3.ExprRef] = list(candidate_map.keys())

        combinations: List[Dict[z3.ExprRef, CandidateBinding]] = []

        def _backtrack(index: int, current: Dict[z3.ExprRef, CandidateBinding], owner: Optional[Any]) -> None:
            if index >= len(ordered_exprs):
                combinations.append(dict(current))
                return

            expr = ordered_exprs[index]
            for candidate in candidate_map[expr]:
                candidate_owner = candidate.owner
                if owner is not None and candidate_owner not in (None, owner):
                    continue
                next_owner = owner
                if owner is None and candidate_owner is not None:
                    next_owner = candidate_owner
                current[expr] = candidate
                _backtrack(index + 1, current, next_owner)
                current.pop(expr, None)

        _backtrack(0, {}, None)

        if not combinations:
            self._debug_set_add_expansions.append({
                "status": "no_combinations",
                "dynamic_exprs": [expr.decl().name() if z3.is_const(expr) else str(expr) for expr in ordered_exprs],
                "candidate_counts": {expr.decl().name() if z3.is_const(expr) else str(expr): len(candidate_map.get(expr, [])) for expr in ordered_exprs},
            })
            if allow_queue:
                if not any(entry[0] is typed_set and entry[1] is guard_expr and entry[2] is element_expr for entry in self._pending_set_add_expansions):
                    self._pending_set_add_expansions.append((typed_set, guard_expr, element_expr))
            return False

        added_any = False

        for combo in combinations:
            substitutions = [(expr, binding.expr) for expr, binding in combo.items()]

            substituted_guard = guard_expr
            if substituted_guard is not None:
                substituted_guard = z3.simplify(z3.substitute(substituted_guard, substitutions))

            substituted_element_expr = element_expr
            if substituted_element_expr is not None:
                substituted_element_expr = z3.simplify(z3.substitute(substituted_element_expr, substitutions))

            if substituted_element_expr is None or not isinstance(substituted_element_expr, z3.ExprRef):
                continue

            typed_set.add_element(substituted_element_expr, substituted_guard)
            added_any = True

        self._debug_set_add_expansions.append({
            "status": "added" if added_any else "no_add",
            "dynamic_exprs": [expr.decl().name() if z3.is_const(expr) else str(expr) for expr in ordered_exprs],
            "candidate_counts": {expr.decl().name() if z3.is_const(expr) else str(expr): len(candidate_map.get(expr, [])) for expr in ordered_exprs},
            "combination_count": len(combinations),
        })
        if added_any:
            self._mark_typed_collections_dirty()
        return added_any

    def _retry_pending_set_add_expansions(self) -> bool:
        if not self._pending_set_add_expansions:
            return False

        expanded_any = False
        remaining: List[Tuple[TypedSetValue, Optional[z3.ExprRef], Optional[z3.ExprRef]]] = []
        for typed_set, guard_expr, element_expr in self._pending_set_add_expansions:
            if self._expand_set_add_candidates(typed_set, guard_expr, element_expr, allow_queue=False):
                expanded_any = True
            else:
                remaining.append((typed_set, guard_expr, element_expr))

        self._pending_set_add_expansions = remaining
        return expanded_any

    def _finalize_typed_collections(self) -> None:
        if not self._tracked_typed_sets:
            return

        for typed_set in self._tracked_typed_sets.values():
            if not isinstance(typed_set, TypedSetValue):
                continue

            size_symbol = self._ensure_typed_set_size_symbol(typed_set)
            guard_terms = typed_set.element_guards

            size_expr: z3.ArithRef = z3.IntVal(0)
            if guard_terms:
                terms: List[z3.ArithRef] = []
                for guard in guard_terms:
                    guard_expr = guard if guard is not None else z3.BoolVal(True)
                    terms.append(z3.If(guard_expr, z3.IntVal(1), z3.IntVal(0)))

                size_expr = terms[0]
                for term in terms[1:]:
                    size_expr = size_expr + term

                self.solver.add(size_symbol <= z3.IntVal(len(guard_terms)))
            else:
                size_expr = z3.IntVal(0)
                self.solver.add(size_symbol <= z3.IntVal(0))

            self.solver.add(size_symbol == size_expr)
            self.solver.add(size_symbol >= z3.IntVal(0))

        self._typed_collections_finalized = True

    def _mark_typed_collections_dirty(self) -> None:
        if self.value_system is not None:
            return
        self._typed_collections_finalized = False

    def _ensure_typed_collections_finalized(self) -> None:
        if self.value_system is not None:
            return
        if self._typed_collections_finalized:
            return
        self._retry_pending_set_add_expansions()
        self._finalize_typed_collections()

    def _create_typed_set_value(
        self,
        rule: RVMRule,
        reg_index: int,
        reg_type: Optional[RegorusType],
        *,
        suffix: str = "set",
    ) -> TypedSetValue:
        sanitized_rule = rule.name.replace('.', '_')
        base_name = f"{sanitized_rule}_r{reg_index}_{suffix}"
        element_type = reg_type.element_type if isinstance(reg_type, SetType) else None
        typed_set = TypedSetValue(base_name, element_type)
        self._register_typed_set(typed_set)
        return typed_set

    def _ensure_typed_set_symbol(self, typed_set: TypedSetValue) -> z3.ExprRef:
        def allocator(base: str) -> z3.ExprRef:
            self._typed_set_symbol_counter += 1
            sanitized = self._sanitize_span_name(base) or "set"
            symbol_name = f"{sanitized}_{self._typed_set_symbol_counter}"
            symbol = z3.Const(symbol_name, self._typed_set_result_sort)
            self._typed_set_placeholders[symbol.decl().name()] = typed_set
            return symbol

        self._register_typed_set(typed_set)
        symbol = typed_set.ensure_symbol(allocator)
        self._typed_set_placeholders.setdefault(symbol.decl().name(), typed_set)
        return symbol

    def _ensure_typed_set_size_symbol(self, typed_set: TypedSetValue) -> z3.ArithRef:
        def allocator(base: str) -> z3.ArithRef:
            self._typed_set_size_counter += 1
            sanitized = self._sanitize_span_name(base) or "set"
            symbol_name = f"{sanitized}_size_{self._typed_set_size_counter}"
            return z3.Int(symbol_name)

        return typed_set.ensure_size_symbol(allocator)

    def _ensure_typed_array_symbol(self, typed_array: TypedArrayValue) -> z3.ExprRef:
        def allocator(base: str) -> z3.ExprRef:
            self._typed_array_symbol_counter += 1
            sanitized = self._sanitize_span_name(base) or "array"
            symbol_name = f"{sanitized}_{self._typed_array_symbol_counter}"
            symbol = z3.Const(symbol_name, self._typed_array_result_sort)
            self._typed_array_placeholders[symbol.decl().name()] = typed_array
            return symbol

        symbol = typed_array.ensure_symbol(allocator)
        self._typed_array_placeholders.setdefault(symbol.decl().name(), typed_array)
        return symbol

    def _allocate_array_length_symbol(self, base: str) -> z3.ArithRef:
        self._typed_array_length_counter += 1
        sanitized = self._sanitize_span_name(base) or "array"
        symbol_name = f"{sanitized}_len_{self._typed_array_length_counter}"
        return z3.Int(symbol_name)

    def _typed_new_int_symbol(self, base: str) -> z3.ArithRef:
        self._typed_int_symbol_counter += 1
        sanitized = self._sanitize_span_name(base) or "int"
        symbol_name = f"{sanitized}_{self._typed_int_symbol_counter}"
        return z3.Int(symbol_name)

    def _populate_typed_object_field_types(
        self,
        typed_obj: TypedObjectValue,
        obj_type: ObjectType,
    ) -> None:
        for field_name, field_info in obj_type.fields.items():
            field_type = field_info.type
            typed_obj.field_types[field_name] = field_type

            if isinstance(field_type, ObjectType):
                def build_subobject(_: str) -> TypedObjectValue:
                    return TypedObjectValue(
                        f"{typed_obj.name}_{self._sanitize_span_name(field_name) or 'obj'}"
                    )

                sub = typed_obj.ensure_subobject(field_name, build_subobject)
                self._populate_typed_object_field_types(sub, field_type)

    def _typed_object_equality(
        self,
        left_obj: TypedObjectValue,
        right_obj: TypedObjectValue,
        left_type: Optional[RegorusType],
        right_type: Optional[RegorusType],
    ) -> z3.BoolRef:
        object_type: Optional[ObjectType] = None
        if isinstance(left_type, ObjectType):
            object_type = left_type
        elif isinstance(right_type, ObjectType):
            object_type = right_type

        keys: Set[str] = set()
        if isinstance(object_type, ObjectType):
            keys.update(object_type.fields.keys())
        keys.update(left_obj.fields.keys())
        keys.update(right_obj.fields.keys())
        keys.update(left_obj.field_types.keys())
        keys.update(right_obj.field_types.keys())

        comparisons: List[z3.BoolRef] = []

        for key in sorted(keys):
            field_type: Optional[RegorusType] = None
            if isinstance(object_type, ObjectType):
                field_info = object_type.fields.get(key)
                if field_info is not None:
                    field_type = field_info.type

            left_field = left_obj.fields.get(key)
            right_field = right_obj.fields.get(key)

            if (
                isinstance(field_type, ObjectType)
                or isinstance(left_field, TypedObjectValue)
                or isinstance(right_field, TypedObjectValue)
            ):
                def build_left(_: str) -> TypedObjectValue:
                    return TypedObjectValue(
                        f"{left_obj.name}_{self._sanitize_span_name(key) or 'obj'}"
                    )

                def build_right(_: str) -> TypedObjectValue:
                    return TypedObjectValue(
                        f"{right_obj.name}_{self._sanitize_span_name(key) or 'obj'}"
                    )

                left_sub = (
                    left_field
                    if isinstance(left_field, TypedObjectValue)
                    else left_obj.ensure_subobject(key, build_left)
                )
                right_sub = (
                    right_field
                    if isinstance(right_field, TypedObjectValue)
                    else right_obj.ensure_subobject(key, build_right)
                )

                if isinstance(field_type, ObjectType):
                    self._populate_typed_object_field_types(left_sub, field_type)
                    self._populate_typed_object_field_types(right_sub, field_type)

                comparisons.append(
                    self._typed_object_equality(left_sub, right_sub, field_type, field_type)
                )
                continue

            if isinstance(left_field, TypedSetValue) or isinstance(right_field, TypedSetValue) or isinstance(field_type, SetType):
                def ensure_set_expr(owner: TypedObjectValue, field_value: Any) -> z3.ExprRef:
                    if isinstance(field_value, TypedSetValue):
                        return self._ensure_typed_set_symbol(field_value)
                    if isinstance(field_value, z3.ExprRef):
                        return field_value
                    temp_set = TypedSetValue(
                        f"{owner.name}_{self._sanitize_span_name(key) or 'set'}",
                        field_type.element_type if isinstance(field_type, SetType) else None,
                    )
                    return self._ensure_typed_set_symbol(temp_set)

                left_expr = ensure_set_expr(left_obj, left_field)
                right_expr = ensure_set_expr(right_obj, right_field)
                comparisons.append(left_expr == right_expr)
                continue

            if not isinstance(left_field, z3.ExprRef):
                left_field = left_obj.get_or_create_field_expr(
                    key,
                    lambda _, captured_type=field_type: self._typed_object_placeholder_symbol(left_obj, key, captured_type),
                    field_type,
                )

            if not isinstance(right_field, z3.ExprRef):
                right_field = right_obj.get_or_create_field_expr(
                    key,
                    lambda _, captured_type=field_type: self._typed_object_placeholder_symbol(right_obj, key, captured_type),
                    field_type,
                )

            left_expr, right_expr = self._align_typed_operands(left_field, right_field, field_type, field_type)
            comparisons.append(left_expr == right_expr)

        if not comparisons:
            return z3.BoolVal(True)
        if len(comparisons) == 1:
            return comparisons[0]
        return z3.And(*comparisons)

    def _align_typed_operands(
        self,
        left_expr: z3.ExprRef,
        right_expr: z3.ExprRef,
        left_type: Optional[RegorusType],
        right_type: Optional[RegorusType],
        *,
        force_numeric: bool = False,
    ) -> Tuple[z3.ExprRef, z3.ExprRef]:
        number_kinds = {PrimitiveKind.NUMBER}

        def is_number_type(reg_type: Optional[RegorusType]) -> bool:
            if isinstance(reg_type, PrimitiveType):
                return reg_type.kind in number_kinds
            if isinstance(reg_type, NumberLiteral):
                return True
            if isinstance(reg_type, UnionType):
                return any(is_number_type(member) for member in reg_type.members)
            return False

        if force_numeric or is_number_type(left_type) or is_number_type(right_type):
            left_expr = self._coerce_expr_to_real(left_expr)
            right_expr = self._coerce_expr_to_real(right_expr)

        return left_expr, right_expr

    def _coerce_expr_to_real(self, expr: z3.ExprRef) -> z3.ExprRef:
        try:
            sort_kind = expr.sort().kind()
        except AttributeError:
            return expr
        if sort_kind == z3.Z3_INT_SORT:
            return z3.ToReal(expr)
        return expr

    def _collect_rule_bodies(self, rule_index: int) -> List[List[RVMInstruction]]:
        if not self.program:
            return []

        instructions = self.program.instructions
        total = len(instructions)
        idx = 0
        bodies: List[List[RVMInstruction]] = []

        while idx < total:
            instr = instructions[idx]
            if instr.opcode == "RuleInit" and instr.args and instr.args[0] == rule_index:
                idx += 1
                branch: List[RVMInstruction] = []
                while idx < total and instructions[idx].opcode != "RuleReturn":
                    branch.append(instructions[idx])
                    idx += 1
                bodies.append(branch)
            else:
                idx += 1
        return bodies

    def _compute_typed_expectations(
        self,
        body: List[RVMInstruction],
        register_types: Mapping[int, RegorusType],
    ) -> Tuple[Dict[int, PrimitiveKind], Dict[int, RegorusType]]:
        expected_kinds: Dict[int, PrimitiveKind] = {}
        known_types: Dict[int, RegorusType] = dict(register_types)

        def _record_kind(reg: int, kind: PrimitiveKind) -> None:
            expected_kinds[reg] = kind
            if kind is PrimitiveKind.STRING:
                known_types[reg] = PrimitiveType(PrimitiveKind.STRING)
            elif kind is PrimitiveKind.BOOL:
                known_types[reg] = PrimitiveType(PrimitiveKind.BOOL)
            elif kind is PrimitiveKind.NUMBER:
                known_types[reg] = PrimitiveType(PrimitiveKind.NUMBER)

        for instruction in body:
            opcode = instruction.opcode
            args = instruction.args

            if opcode == "Load":
                literal_idx, dest_reg = args
                literal_value = self.program.literals[literal_idx]
                if isinstance(literal_value, bool):
                    _record_kind(dest_reg, PrimitiveKind.BOOL)
                elif isinstance(literal_value, str):
                    _record_kind(dest_reg, PrimitiveKind.STRING)
                elif isinstance(literal_value, (int, float)):
                    _record_kind(dest_reg, PrimitiveKind.NUMBER)
                continue

            if opcode == "LoadBool":
                dest_reg = args[0]
                _record_kind(dest_reg, PrimitiveKind.BOOL)
                continue

            if opcode == "Move":
                src_reg, dest_reg = args
                src_kind = expected_kinds.get(src_reg) or self._primitive_kind_from_type(known_types.get(src_reg))
                if src_kind is not None:
                    _record_kind(dest_reg, src_kind)
                continue

            if opcode in {"Add", "Sub", "Mul", "Div"}:
                left_reg, right_reg, dest_reg = args
                _record_kind(left_reg, PrimitiveKind.NUMBER)
                _record_kind(right_reg, PrimitiveKind.NUMBER)
                _record_kind(dest_reg, PrimitiveKind.NUMBER)
                continue

            if opcode in {"Gt", "Ge", "Lt", "Le"}:
                left_reg, right_reg, dest_reg = args
                _record_kind(left_reg, PrimitiveKind.NUMBER)
                _record_kind(right_reg, PrimitiveKind.NUMBER)
                _record_kind(dest_reg, PrimitiveKind.BOOL)
                continue

            if opcode == "Eq":
                left_reg, right_reg, dest_reg = args
                left_kind = expected_kinds.get(left_reg) or self._primitive_kind_from_type(known_types.get(left_reg))
                right_kind = expected_kinds.get(right_reg) or self._primitive_kind_from_type(known_types.get(right_reg))
                if left_kind and not right_kind:
                    _record_kind(right_reg, left_kind)
                    right_kind = left_kind
                elif right_kind and not left_kind:
                    _record_kind(left_reg, right_kind)
                    left_kind = right_kind
                _record_kind(dest_reg, PrimitiveKind.BOOL)
                continue

            if opcode == "AssertCondition":
                condition_reg = args[0]
                _record_kind(condition_reg, PrimitiveKind.BOOL)
                continue

            if opcode == "Not":
                dest_reg, operand_reg = args
                _record_kind(operand_reg, PrimitiveKind.BOOL)
                _record_kind(dest_reg, PrimitiveKind.BOOL)
                continue

            if opcode == "LoadInput":
                continue

            if opcode == "CallRule":
                callee_index, dest_reg = args
                callee_types = self._get_rule_type_map(callee_index)
                callee_kind = self._primitive_kind_from_type(callee_types.get(0))
                if callee_kind is not None:
                    _record_kind(dest_reg, callee_kind)
                continue

            if opcode in {"ChainedIndex", "IndexLiteral"}:
                continue

            if opcode in {"RuleInit", "RuleReturn"}:
                continue

        return expected_kinds, known_types

    def _get_entrypoint_rule_index(self) -> Optional[int]:
        if not self.program or not self.program.rules:
            return None

        entry_index = getattr(self.program, "entrypoint", 0)
        if not isinstance(entry_index, int):
            entry_index = 0

        if entry_index < 0 or entry_index >= len(self.program.rules):
            entry_index = 0

        return entry_index

    def _interpret_typed_dispatch(
        self,
        cache: Dict[int, Dict[int, Any]],
    ) -> Optional[z3.ExprRef]:
        if not self.program:
            return None

        dispatcher_registers: Dict[int, z3.ExprRef] = {}
        instructions = self.program.instructions or []

        for instruction in instructions:
            opcode = instruction.opcode

            if opcode == "RuleInit":
                break

            if opcode == "Load":
                literal_idx, dest_reg = instruction.args
                literal_value = self.program.literals[literal_idx]
                dispatcher_registers[dest_reg] = self._literal_to_typed_expr(literal_value, None)
                continue

            if opcode == "Move":
                src_reg, dest_reg = instruction.args
                source_expr = dispatcher_registers.get(src_reg)
                if source_expr is not None:
                    dispatcher_registers[dest_reg] = source_expr
                continue

            if opcode == "CallRule":
                callee_index, dest_reg = instruction.args
                callee_registers = cache.get(callee_index)
                if callee_registers is None:
                    callee_registers = self._execute_rule_typed(callee_index, cache)
                callee_result = callee_registers.get(0)
                if callee_result is not None:
                    dispatcher_registers[dest_reg] = callee_result
                continue

            if opcode == "Return":
                src_reg = instruction.args[0]
                return dispatcher_registers.get(src_reg)

        return None

    def _get_builtin_call_metadata(
        self,
        params_index: Optional[int],
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        if self.program is None or params_index is None:
            return None, None

        params_list = getattr(self.program, "builtin_call_params", []) or []
        if params_index < 0 or params_index >= len(params_list):
            return None, None

        call_params = params_list[params_index]
        builtin_index = call_params.get("builtin_index")
        builtin_name: Optional[str] = None

        info_table = getattr(self.program, "builtin_info_table", []) or []
        if isinstance(builtin_index, int) and 0 <= builtin_index < len(info_table):
            builtin_name = info_table[builtin_index].get("name")

        if not builtin_name:
            builtin_name = call_params.get("builtin")

        return builtin_name, call_params

    def _typed_evaluate_builtin(
        self,
        rule: RVMRule,
        builtin_name: Optional[str],
        dest_reg: int,
        arg_regs: Sequence[int],
        register_values: Dict[int, Any],
        register_types: Dict[int, RegorusType],
        known_types: Dict[int, RegorusType],
    ) -> Tuple[z3.ExprRef, RegorusType]:
        name = (builtin_name or "").lower()

        if name == "count":
            if len(arg_regs) != 1:
                raise ValueError("Builtin 'count' expects exactly one argument in typed conversion")

            arg_reg = arg_regs[0]
            arg_value = register_values.get(arg_reg)
            arg_type = register_types.get(arg_reg) or known_types.get(arg_reg)

            resolved_set = self._resolve_typed_set_from_value(arg_value)
            if resolved_set is None and isinstance(arg_type, SetType):
                resolved_set = self._resolve_typed_set_from_value(register_values.get(arg_reg))

            if resolved_set is not None:
                size_int = self._ensure_typed_set_size_symbol(resolved_set)
                self.solver.add(size_int >= 0)
                count_expr = z3.ToReal(size_int)
                return count_expr, PrimitiveType(PrimitiveKind.NUMBER)

            if isinstance(arg_value, TypedSetValue):
                size_int = self._ensure_typed_set_size_symbol(arg_value)
                self.solver.add(size_int >= 0)
                count_expr = z3.ToReal(size_int)
            elif isinstance(arg_value, TypedArrayValue):
                length_int = arg_value.ensure_length_symbol(self._allocate_array_length_symbol)
                self.solver.add(length_int >= 0)
                count_expr = z3.ToReal(length_int)
            elif isinstance(arg_type, SetType):
                typed_set = register_values.get(arg_reg)
                if not isinstance(typed_set, TypedSetValue):
                    typed_set = self._create_typed_set_value(rule, arg_reg, arg_type, suffix="count")
                    register_values[arg_reg] = typed_set
                size_int = self._ensure_typed_set_size_symbol(typed_set)
                self.solver.add(size_int >= 0)
                count_expr = z3.ToReal(size_int)
            elif isinstance(arg_type, ArrayType):
                typed_array = register_values.get(arg_reg)
                if not isinstance(typed_array, TypedArrayValue):
                    typed_array = TypedArrayValue(f"{rule.name.replace('.', '_')}_r{arg_reg}_arr")
                    typed_array.element_type = arg_type.element_type
                    register_values[arg_reg] = typed_array
                length_int = typed_array.ensure_length_symbol(self._allocate_array_length_symbol)
                self.solver.add(length_int >= 0)
                count_expr = z3.ToReal(length_int)
            else:
                fallback_int = self._typed_new_int_symbol(f"{rule.name.replace('.', '_')}_r{dest_reg}_count")
                self.solver.add(fallback_int >= 0)
                count_expr = z3.ToReal(fallback_int)

            return count_expr, PrimitiveType(PrimitiveKind.NUMBER)

        raise NotImplementedError(f"Builtin '{builtin_name}' is not supported in typed conversion")

    def _execute_rule_typed(self, rule_index: int, cache: Dict[int, Dict[int, Any]]) -> Dict[int, Any]:
        if rule_index in cache:
            return cache[rule_index]

        if not self.program:
            raise ValueError("No RVM program loaded")

        rule = self.program.rules[rule_index]
        rule_kind_lower = (rule.kind or "").lower()
        base_register_types = dict(self._get_rule_type_map(rule_index))
        bodies = self._collect_rule_bodies(rule_index)
        if not bodies:
            raise ValueError(f"Rule {rule.name} has no executable bodies for typed conversion")

        instruction_index_map = {
            id(instr): idx for idx, instr in enumerate(self.program.instructions)
        }

        def evaluate_branch(
            body: List[RVMInstruction],
            branch_index: int,
        ) -> Tuple[Dict[int, Any], Dict[int, RegorusType], Dict[int, RegorusType], z3.BoolRef]:
            register_types: Dict[int, RegorusType] = dict(base_register_types)
            register_values: Dict[int, Any] = {}
            expected_kinds, inferred_types = self._compute_typed_expectations(body, register_types)
            known_types: Dict[int, RegorusType] = dict(inferred_types)

            def is_unknown_type(reg_type: Optional[RegorusType]) -> bool:
                if reg_type is None:
                    return True
                if reg_type is UNKNOWN:
                    return True
                if isinstance(reg_type, RegorusType) and reg_type.is_unknown():
                    return True
                return False

            def ensure_register_expr(reg: int) -> z3.ExprRef:
                value = register_values.get(reg)
                if isinstance(value, z3.ExprRef):
                    return value
                if isinstance(value, TypedObjectValue):
                    raise TypeError(f"Register r{reg} in {rule.name} holds an object; field access is required")
                if isinstance(value, TypedSetValue):
                    return self._ensure_typed_set_symbol(value)
                if isinstance(value, TypedArrayValue):
                    return self._ensure_typed_array_symbol(value)
                reg_type = register_types.get(reg) or known_types.get(reg) or UNKNOWN
                if not self._is_supported_typed_type(reg_type):
                    raise TypeError(f"Register r{reg} in {rule.name} has unsupported type {reg_type}")
                symbol = self._typed_fresh_symbol(rule, reg, reg_type)
                register_values[reg] = symbol
                return symbol

            def assign_expr(reg: int, expr: z3.ExprRef, reg_type: Optional[RegorusType] = None) -> None:
                register_values[reg] = expr
                if reg_type is not None:
                    register_types[reg] = reg_type
                    if reg_type is not UNKNOWN:
                        known_types[reg] = reg_type
                    else:
                        known_types.pop(reg, None)

            def refine_register_type(reg: int, kind: PrimitiveKind) -> RegorusType:
                current = register_types.get(reg) or known_types.get(reg)

                if current is None or current is UNKNOWN or (isinstance(current, RegorusType) and current.is_unknown()):
                    refined = PrimitiveType(kind)
                    register_types[reg] = refined
                    known_types[reg] = refined
                    existing_expr = register_values.get(reg)
                    if isinstance(existing_expr, z3.ExprRef):
                        expected_sort = self._typed_sort_for_type(refined)
                        if expected_sort is not None and existing_expr.sort() != expected_sort:
                            register_values[reg] = self._typed_fresh_symbol(rule, reg, refined)
                    return refined

                if isinstance(current, PrimitiveType):
                    if current.kind is kind:
                        return current
                    raise TypeError(
                        f"Register r{reg} in {rule.name} expected {kind.value} but has {current.kind.value}"
                    )

                if isinstance(current, NumberLiteral):
                    if kind is PrimitiveKind.NUMBER:
                        return current
                    raise TypeError(
                        f"Register r{reg} in {rule.name} expected {kind.value} but has numeric literal type"
                    )

                if isinstance(current, UnionType):
                    compatible = [member for member in current.members if self._primitive_kind_from_type(member) is kind]
                    if not compatible:
                        raise TypeError(
                            f"Register r{reg} in {rule.name} expected {kind.value} but has incompatible union {current}"
                        )
                    refined = compatible[0] if len(compatible) == 1 else PrimitiveType(kind)
                    register_types[reg] = refined
                    known_types[reg] = refined
                    existing_expr = register_values.get(reg)
                    if isinstance(existing_expr, z3.ExprRef):
                        expected_sort = self._typed_sort_for_type(refined)
                        if expected_sort is not None and existing_expr.sort() != expected_sort:
                            register_values[reg] = self._typed_fresh_symbol(rule, reg, refined)
                    return refined

                raise TypeError(
                    f"Register r{reg} in {rule.name} expected primitive kind {kind.value} but has unsupported type {current}"
                )

            def ensure_composite_register(reg: Optional[int], context: str) -> Any:
                if reg is None:
                    return None
                existing_value = register_values.get(reg)
                if existing_value is not None:
                    return existing_value

                reg_type = register_types.get(reg) or known_types.get(reg)

                object_type = self._resolve_object_type(reg_type)
                if object_type is not None:
                    obj_name = f"{rule.name.replace('.', '_')}_r{reg}_{context}"
                    typed_obj = TypedObjectValue(obj_name)
                    self._populate_typed_object_field_types(typed_obj, object_type)
                    register_values[reg] = typed_obj
                    register_types[reg] = object_type
                    if object_type is not UNKNOWN:
                        known_types[reg] = object_type
                    else:
                        known_types.pop(reg, None)
                    return typed_obj

                set_type = self._resolve_set_type(reg_type)
                if set_type is not None:
                    typed_set = self._create_typed_set_value(rule, reg, set_type)
                    typed_set.element_type = set_type.element_type
                    register_values[reg] = typed_set
                    register_types[reg] = set_type
                    if set_type.element_type is not UNKNOWN:
                        known_types[reg] = set_type
                    else:
                        known_types.pop(reg, None)
                    return typed_set

                ensure_register_expr(reg)
                return register_values.get(reg)

            accumulated_asserts: List[z3.BoolRef] = []
            current_guard_expr: z3.BoolRef = z3.BoolVal(True)
            pending_span_targets: Optional[Tuple[SpanTarget, ...]] = None

            def flush_pending_spans() -> None:
                nonlocal pending_span_targets
                if not pending_span_targets:
                    return
                guard = current_guard_expr
                if z3.is_true(guard):
                    pending_span_targets = None
                    return
                for target in pending_span_targets:
                    self._add_span_hit_expr(target, guard)
                pending_span_targets = None

            pending_set_element_expr: Optional[z3.ExprRef] = None
            loop_context_stack: List[Dict[str, Any]] = []

            for instruction in body:
                opcode = instruction.opcode
                args = instruction.args

                span_targets: List[SpanTarget] = []
                if self.cover_targets:
                    instr_idx = instruction_index_map.get(id(instruction))
                    if instr_idx is not None:
                        span_targets = self._span_targets_by_instruction.get(instr_idx, []) or []

                current_span_tuple: Optional[Tuple[SpanTarget, ...]] = tuple(span_targets) if span_targets else None

                if pending_span_targets and current_span_tuple != pending_span_targets:
                    flush_pending_spans()

                def record_span(expr: Optional[z3.BoolRef] = None) -> None:
                    nonlocal pending_span_targets
                    if current_span_tuple is None:
                        return
                    pending_span_targets = current_span_tuple

                if opcode == "Load":
                    literal_idx, dest_reg = args
                    literal_value = self.program.literals[literal_idx]
                    reg_type = register_types.get(dest_reg)
                    if reg_type is None or reg_type is UNKNOWN:
                        if isinstance(literal_value, str):
                            reg_type = PrimitiveType(PrimitiveKind.STRING)
                        elif isinstance(literal_value, bool):
                            reg_type = PrimitiveType(PrimitiveKind.BOOL)
                        elif isinstance(literal_value, (int, float)):
                            reg_type = PrimitiveType(PrimitiveKind.NUMBER)
                    expr = self._literal_to_typed_expr(literal_value, reg_type)
                    assign_expr(dest_reg, expr, reg_type)
                    record_span()
                    continue

                if opcode == "LoadBool":
                    dest_reg, value = args
                    expr = z3.BoolVal(bool(value))
                    assign_expr(dest_reg, expr, PrimitiveType(PrimitiveKind.BOOL))
                    record_span()
                    continue

                if opcode == "LoadInput":
                    dest_reg = args[0]
                    if self._typed_input_root is None:
                        obj_name = f"{rule.name.replace('.', '_')}_r{dest_reg}_input"
                        typed_object = TypedObjectValue(obj_name)
                        self._typed_input_root = typed_object
                    else:
                        typed_object = self._typed_input_root
                    register_values[dest_reg] = typed_object
                    inferred_type = register_types.get(dest_reg)
                    schema = getattr(self, "_input_schema", None)
                    schema_type = self._regorus_type_from_schema(schema) if isinstance(schema, dict) else None
                    if isinstance(schema_type, ObjectType):
                        self._populate_typed_object_field_types(typed_object, schema_type)

                    resolved_type: Optional[RegorusType]
                    if inferred_type is None or inferred_type is UNKNOWN:
                        resolved_type = schema_type
                    else:
                        resolved_type = inferred_type

                    if resolved_type is None:
                        register_types[dest_reg] = UNKNOWN
                        known_types.pop(dest_reg, None)
                    else:
                        register_types[dest_reg] = resolved_type
                        if resolved_type is not UNKNOWN:
                            known_types[dest_reg] = resolved_type
                    if self._typed_input_root is None:
                        self._typed_input_root = typed_object
                    record_span()
                    continue

                if opcode == "ChainedIndex":
                    params_index = args[0]
                    params_list = getattr(self.program, "chained_index_params", [])
                    if params_index >= len(params_list):
                        raise IndexError(f"ChainedIndex params_index {params_index} out of range for typed conversion")
                    chain_params = params_list[params_index]
                    source_reg = chain_params.get("root")
                    dest_reg = chain_params.get("dest")
                    path_components = chain_params.get("path_components", [])

                    ensure_composite_register(source_reg, "chained_index")
                    current_value = register_values.get(source_reg)
                    if current_value is None:
                        raise TypeError("Typed conversion could not resolve ChainedIndex root register")

                    current_type = register_types.get(source_reg) or known_types.get(source_reg)
                    if is_unknown_type(current_type):
                        current_type = None

                    def fetch_register_type(reg_index: Optional[int]) -> Optional[RegorusType]:
                        if reg_index is None:
                            return None
                        reg_type = register_types.get(reg_index)
                        if reg_type is None or is_unknown_type(reg_type):
                            reg_type = known_types.get(reg_index)
                        return None if is_unknown_type(reg_type) else reg_type

                    def update_register(reg_index: int, reg_type: Optional[RegorusType]) -> None:
                        if reg_type is None:
                            register_types[reg_index] = UNKNOWN
                            known_types.pop(reg_index, None)
                        else:
                            register_types[reg_index] = reg_type
                            if reg_type is not UNKNOWN:
                                known_types[reg_index] = reg_type
                            else:
                                known_types.pop(reg_index, None)

                    def object_field_type(container_type: Optional[RegorusType], field_name: str) -> Optional[RegorusType]:
                        if isinstance(container_type, ObjectType):
                            field_info = container_type.fields.get(field_name)
                            if field_info is not None and not is_unknown_type(field_info.type):
                                return field_info.type
                            if container_type.additional and not is_unknown_type(container_type.additional):
                                return container_type.additional
                            return None
                        if isinstance(container_type, UnionType):
                            combined: Optional[RegorusType] = None
                            for member in container_type.members:
                                candidate = object_field_type(member, field_name)
                                if candidate is None:
                                    continue
                                combined = candidate if combined is None else combined.join(candidate)
                            return combined
                        return None

                    def dynamic_object_field_type(container_type: Optional[RegorusType]) -> Optional[RegorusType]:
                        if isinstance(container_type, ObjectType):
                            member_types = [field.type for field in container_type.fields.values() if not is_unknown_type(field.type)]
                            if container_type.additional and not is_unknown_type(container_type.additional):
                                member_types.append(container_type.additional)
                            if not member_types:
                                return None
                            result = member_types[0]
                            for candidate in member_types[1:]:
                                result = result.join(candidate)
                            return result
                        if isinstance(container_type, UnionType):
                            combined: Optional[RegorusType] = None
                            for member in container_type.members:
                                candidate = dynamic_object_field_type(member)
                                if candidate is None:
                                    continue
                                combined = candidate if combined is None else combined.join(candidate)
                            return combined
                        return None

                    def array_element_type(container_type: Optional[RegorusType]) -> Optional[RegorusType]:
                        if isinstance(container_type, ArrayType):
                            return container_type.element_type
                        if isinstance(container_type, UnionType):
                            combined: Optional[RegorusType] = None
                            for member in container_type.members:
                                candidate = array_element_type(member)
                                if candidate is None:
                                    continue
                                combined = candidate if combined is None else combined.join(candidate)
                            return combined
                        return None

                    assigned_final_value = False

                    for idx_component, component in enumerate(path_components):
                        is_last_component = idx_component == len(path_components) - 1

                        if "Literal" in component:
                            literal_idx = component["Literal"]
                            if literal_idx >= len(self.program.literals):
                                raise IndexError(f"Literal index {literal_idx} out of range in ChainedIndex path")
                            literal_value = self.program.literals[literal_idx]

                            if isinstance(current_value, TypedObjectValue):
                                if not isinstance(literal_value, str):
                                    raise NotImplementedError("Typed ChainedIndex expects string literals for object access")
                                field_name = literal_value
                                next_type = object_field_type(current_type, field_name)

                                if not is_last_component:
                                    if isinstance(next_type, ObjectType):
                                        def build_subobject(key: str) -> TypedObjectValue:
                                            return TypedObjectValue(f"{current_value.name}_{self._sanitize_span_name(key) or 'obj'}")

                                        subobject = current_value.ensure_subobject(field_name, build_subobject)
                                        if isinstance(next_type, ObjectType):
                                            self._populate_typed_object_field_types(subobject, next_type)
                                        if next_type is not None:
                                            current_value.field_types[field_name] = next_type
                                        current_value = subobject
                                        current_type = next_type
                                        continue

                                    if isinstance(next_type, ArrayType):
                                        def build_array(key: str) -> TypedArrayValue:
                                            array_name = f"{current_value.name}_{self._sanitize_span_name(key) or 'array'}"
                                            typed_array = TypedArrayValue(array_name)
                                            typed_array.element_type = next_type.element_type
                                            return typed_array

                                        typed_array = current_value.ensure_array(field_name, build_array)
                                        if typed_array.element_type is None and isinstance(next_type, ArrayType):
                                            typed_array.element_type = next_type.element_type
                                        if next_type is not None:
                                            current_value.field_types[field_name] = next_type
                                        current_value = typed_array
                                        current_type = next_type
                                        continue

                                    raise TypeError("ChainedIndex encountered non-composite literal field before final component")

                                if isinstance(next_type, ObjectType):
                                    def build_subobject(key: str) -> TypedObjectValue:
                                        return TypedObjectValue(f"{current_value.name}_{self._sanitize_span_name(key) or 'obj'}")

                                    subobject = current_value.ensure_subobject(field_name, build_subobject)
                                    self._populate_typed_object_field_types(subobject, next_type)
                                    current_value.field_types[field_name] = next_type
                                    register_values[dest_reg] = subobject
                                    update_register(dest_reg, next_type)
                                elif isinstance(next_type, ArrayType):
                                    def build_array(key: str) -> TypedArrayValue:
                                        array_name = f"{current_value.name}_{self._sanitize_span_name(key) or 'array'}"
                                        typed_array = TypedArrayValue(array_name)
                                        typed_array.element_type = next_type.element_type
                                        return typed_array

                                    typed_array = current_value.ensure_array(field_name, build_array)
                                    if typed_array.element_type is None:
                                        typed_array.element_type = next_type.element_type
                                    current_value.field_types[field_name] = next_type
                                    register_values[dest_reg] = typed_array
                                    update_register(dest_reg, next_type)
                                else:
                                    result_type = next_type
                                    if result_type is None or is_unknown_type(result_type):
                                        expected_kind = expected_kinds.get(dest_reg)
                                        if expected_kind is PrimitiveKind.STRING:
                                            result_type = PrimitiveType(PrimitiveKind.STRING)
                                        elif expected_kind is PrimitiveKind.BOOL:
                                            result_type = PrimitiveType(PrimitiveKind.BOOL)
                                        elif expected_kind is PrimitiveKind.NUMBER:
                                            result_type = PrimitiveType(PrimitiveKind.NUMBER)
                                        else:
                                            fallback_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                                            if not is_unknown_type(fallback_type):
                                                result_type = fallback_type

                                    def build_field(_: str) -> z3.ExprRef:
                                        return self._typed_object_field_symbol(rule, source_reg, field_name, result_type)

                                    expr = current_value.get_or_create_field_expr(field_name, build_field, result_type)
                                    assign_expr(dest_reg, expr, result_type)

                                assigned_final_value = True
                                continue

                            if isinstance(current_value, TypedArrayValue):
                                if not isinstance(literal_value, (int, float)):
                                    raise NotImplementedError("Typed ChainedIndex expects numeric literals for array indices")
                                index_value = int(literal_value)
                                element_type_hint = array_element_type(current_type)
                                if element_type_hint is None:
                                    element_type_hint = UNKNOWN
                                if is_unknown_type(element_type_hint):
                                    array_hint = getattr(current_value, "element_type", None)
                                    if array_hint is not None and not is_unknown_type(array_hint):
                                        element_type_hint = array_hint

                                def build_element(_: int) -> Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue]:
                                    if isinstance(element_type_hint, ObjectType):
                                        element_name = f"{current_value.name}_{index_value}_obj"
                                        typed_obj = TypedObjectValue(element_name)
                                        self._populate_typed_object_field_types(typed_obj, element_type_hint)
                                        return typed_obj
                                    if isinstance(element_type_hint, ArrayType):
                                        element_name = f"{current_value.name}_{index_value}_array"
                                        typed_arr = TypedArrayValue(element_name)
                                        typed_arr.element_type = element_type_hint.element_type
                                        return typed_arr
                                    return self._typed_array_dynamic_element_symbol(current_value, f"idx_{index_value}", element_type_hint)

                                element_value = current_value.ensure_element(index_value, build_element)

                                if not is_last_component:
                                    if isinstance(element_value, TypedObjectValue):
                                        current_value = element_value
                                        current_type = element_type_hint
                                        continue
                                    if isinstance(element_value, TypedArrayValue):
                                        current_value = element_value
                                        current_type = element_type_hint
                                        continue
                                    raise TypeError("ChainedIndex encountered non-composite array element before final component")

                                if isinstance(element_value, TypedObjectValue):
                                    register_values[dest_reg] = element_value
                                    update_register(dest_reg, element_type_hint)
                                elif isinstance(element_value, TypedArrayValue):
                                    register_values[dest_reg] = element_value
                                    update_register(dest_reg, element_type_hint)
                                elif isinstance(element_value, z3.ExprRef):
                                    result_type = element_type_hint
                                    if result_type is None or is_unknown_type(result_type):
                                        expected_kind = expected_kinds.get(dest_reg)
                                        if expected_kind is PrimitiveKind.STRING:
                                            result_type = PrimitiveType(PrimitiveKind.STRING)
                                        elif expected_kind is PrimitiveKind.BOOL:
                                            result_type = PrimitiveType(PrimitiveKind.BOOL)
                                        elif expected_kind is PrimitiveKind.NUMBER:
                                            result_type = PrimitiveType(PrimitiveKind.NUMBER)
                                        else:
                                            fallback_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                                            if not is_unknown_type(fallback_type):
                                                result_type = fallback_type
                                    assign_expr(dest_reg, element_value, result_type)
                                else:
                                    raise TypeError("Unsupported array element type for ChainedIndex result")

                                assigned_final_value = True
                                continue

                            raise TypeError("Typed ChainedIndex literal component encountered unsupported register value")

                        if "Register" in component:
                            reg_index = component["Register"]
                            ensure_register_expr(reg_index)
                            key_type = fetch_register_type(reg_index)

                            if isinstance(current_value, TypedObjectValue):
                                if key_type is not None and isinstance(key_type, PrimitiveType) and key_type.kind is not PrimitiveKind.STRING:
                                    raise TypeError("ChainedIndex dynamic object keys must be strings in typed mode")
                                field_label = f"__dyn_obj_{idx_component}_r{reg_index}"
                                next_type = dynamic_object_field_type(current_type)

                                if not is_last_component:
                                    if isinstance(next_type, ObjectType):
                                        def build_subobject(_: str) -> TypedObjectValue:
                                            return TypedObjectValue(f"{current_value.name}_{self._sanitize_span_name(field_label) or 'obj'}")

                                        subobject = current_value.ensure_subobject(field_label, build_subobject)
                                        if isinstance(next_type, ObjectType):
                                            self._populate_typed_object_field_types(subobject, next_type)
                                        if next_type is not None:
                                            current_value.field_types[field_label] = next_type
                                        current_value = subobject
                                        current_type = next_type
                                        continue

                                    if isinstance(next_type, ArrayType):
                                        def build_array(_: str) -> TypedArrayValue:
                                            array_name = f"{current_value.name}_{self._sanitize_span_name(field_label) or 'array'}"
                                            typed_array = TypedArrayValue(array_name)
                                            typed_array.element_type = next_type.element_type
                                            return typed_array

                                        typed_array = current_value.ensure_array(field_label, build_array)
                                        if typed_array.element_type is None and isinstance(next_type, ArrayType):
                                            typed_array.element_type = next_type.element_type
                                        if next_type is not None:
                                            current_value.field_types[field_label] = next_type
                                        current_value = typed_array
                                        current_type = next_type
                                        continue

                                    raise TypeError("ChainedIndex encountered dynamic object field resolving to non-composite type before final component")

                                if isinstance(next_type, ObjectType):
                                    def build_subobject(_: str) -> TypedObjectValue:
                                        sub_name = f"{current_value.name}_{self._sanitize_span_name(field_label) or 'obj'}"
                                        return TypedObjectValue(sub_name)

                                    subobject = current_value.ensure_subobject(field_label, build_subobject)
                                    self._populate_typed_object_field_types(subobject, next_type)
                                    current_value.field_types[field_label] = next_type
                                    register_values[dest_reg] = subobject
                                    update_register(dest_reg, next_type)
                                elif isinstance(next_type, ArrayType):
                                    def build_array(_: str) -> TypedArrayValue:
                                        array_name = f"{current_value.name}_{self._sanitize_span_name(field_label) or 'array'}"
                                        typed_array = TypedArrayValue(array_name)
                                        typed_array.element_type = next_type.element_type
                                        return typed_array

                                    typed_array = current_value.ensure_array(field_label, build_array)
                                    if typed_array.element_type is None:
                                        typed_array.element_type = next_type.element_type
                                    current_value.field_types[field_label] = next_type
                                    register_values[dest_reg] = typed_array
                                    update_register(dest_reg, next_type)
                                else:
                                    result_type = next_type
                                    if result_type is None or is_unknown_type(result_type):
                                        expected_kind = expected_kinds.get(dest_reg)
                                        if expected_kind is PrimitiveKind.STRING:
                                            result_type = PrimitiveType(PrimitiveKind.STRING)
                                        elif expected_kind is PrimitiveKind.BOOL:
                                            result_type = PrimitiveType(PrimitiveKind.BOOL)
                                        elif expected_kind is PrimitiveKind.NUMBER:
                                            result_type = PrimitiveType(PrimitiveKind.NUMBER)
                                        else:
                                            fallback_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                                            if not is_unknown_type(fallback_type):
                                                result_type = fallback_type

                                    def build_dynamic(_: str) -> z3.ExprRef:
                                        return self._typed_object_field_symbol(rule, source_reg, field_label, result_type)

                                    expr = current_value.get_or_create_field_expr(field_label, build_dynamic, result_type)
                                    assign_expr(dest_reg, expr, result_type)

                                assigned_final_value = True
                                continue

                            if isinstance(current_value, TypedArrayValue):
                                element_type_hint = array_element_type(current_type)
                                if element_type_hint is None:
                                    element_type_hint = UNKNOWN
                                if is_unknown_type(element_type_hint):
                                    array_hint = getattr(current_value, "element_type", None)
                                    if array_hint is not None and not is_unknown_type(array_hint):
                                        element_type_hint = array_hint
                                element_label = f"__dyn_idx_{idx_component}_r{reg_index}"

                                def build_dynamic(_: str) -> Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue]:
                                    if isinstance(element_type_hint, ObjectType):
                                        element_name = f"{current_value.name}_{self._sanitize_span_name(element_label) or 'obj'}"
                                        typed_obj = TypedObjectValue(element_name)
                                        self._populate_typed_object_field_types(typed_obj, element_type_hint)
                                        return typed_obj
                                    if isinstance(element_type_hint, ArrayType):
                                        element_name = f"{current_value.name}_{self._sanitize_span_name(element_label) or 'array'}"
                                        typed_arr = TypedArrayValue(element_name)
                                        typed_arr.element_type = element_type_hint.element_type
                                        return typed_arr
                                    return self._typed_array_dynamic_element_symbol(current_value, element_label, element_type_hint)

                                element_value = current_value.ensure_dynamic_element(element_label, build_dynamic, element_type_hint)

                                if not is_last_component:
                                    if isinstance(element_value, TypedObjectValue):
                                        current_value = element_value
                                        current_type = element_type_hint
                                        continue
                                    if isinstance(element_value, TypedArrayValue):
                                        current_value = element_value
                                        current_type = element_type_hint
                                        continue
                                    raise TypeError("ChainedIndex encountered dynamic array element before final component")

                                if isinstance(element_value, TypedObjectValue):
                                    register_values[dest_reg] = element_value
                                    update_register(dest_reg, element_type_hint)
                                elif isinstance(element_value, TypedArrayValue):
                                    register_values[dest_reg] = element_value
                                    update_register(dest_reg, element_type_hint)
                                elif isinstance(element_value, z3.ExprRef):
                                    result_type = element_type_hint
                                    if result_type is None or is_unknown_type(result_type):
                                        expected_kind = expected_kinds.get(dest_reg)
                                        if expected_kind is PrimitiveKind.STRING:
                                            result_type = PrimitiveType(PrimitiveKind.STRING)
                                        elif expected_kind is PrimitiveKind.BOOL:
                                            result_type = PrimitiveType(PrimitiveKind.BOOL)
                                        elif expected_kind is PrimitiveKind.NUMBER:
                                            result_type = PrimitiveType(PrimitiveKind.NUMBER)
                                        else:
                                            fallback_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                                            if not is_unknown_type(fallback_type):
                                                result_type = fallback_type
                                    assign_expr(dest_reg, element_value, result_type)
                                else:
                                    raise TypeError("Unsupported dynamic array element type for ChainedIndex result")

                                assigned_final_value = True
                                continue

                            raise TypeError("Typed ChainedIndex encountered unsupported register component")

                        raise NotImplementedError("Unsupported ChainedIndex path component in typed mode")

                    if not assigned_final_value:
                        raise TypeError("ChainedIndex did not assign a final value")

                    record_span()
                    continue

                if opcode == "IndexLiteral":
                    container_reg, literal_idx, dest_reg = args
                    if literal_idx >= len(self.program.literals):
                        raise IndexError(f"Literal index {literal_idx} out of range for typed conversion")
                    literal_key = self.program.literals[literal_idx]
                    container_value = register_values.get(container_reg)

                    if not isinstance(container_value, TypedObjectValue):
                        hydrated_object: Optional[TypedObjectValue] = None

                        if isinstance(container_value, z3.ExprRef) and z3.is_app(container_value):
                            decl = container_value.decl()
                            placeholder = self._typed_object_placeholders.get(decl.name()) if self._typed_object_placeholders else None
                            if isinstance(placeholder, TypedObjectValue):
                                hydrated_object = placeholder

                        if hydrated_object is None:
                            composite_value = ensure_composite_register(container_reg, "index")
                            if isinstance(composite_value, TypedObjectValue):
                                hydrated_object = composite_value

                        if hydrated_object is None:
                            placeholder_name = f"{rule.name.replace('.', '_')}_r{container_reg}_index"
                            hydrated_object = TypedObjectValue(placeholder_name)

                        if hydrated_object is not None:
                            register_values[container_reg] = hydrated_object
                            container_type_hint = register_types.get(container_reg) or known_types.get(container_reg)
                            resolved_object_type = self._resolve_object_type(container_type_hint)
                            if resolved_object_type is not None:
                                self._populate_typed_object_field_types(hydrated_object, resolved_object_type)
                                register_types[container_reg] = resolved_object_type
                                if resolved_object_type is not UNKNOWN:
                                    known_types[container_reg] = resolved_object_type
                            else:
                                anonymous_object = ObjectType({})
                                register_types[container_reg] = anonymous_object
                                known_types[container_reg] = anonymous_object

                        container_value = hydrated_object if hydrated_object is not None else container_value

                    if not isinstance(container_value, TypedObjectValue):
                        raise TypeError("Typed conversion expected an object register for IndexLiteral")
                    if not isinstance(literal_key, str):
                        raise NotImplementedError("Typed conversion currently supports string IndexLiteral keys only")

                    container_type = register_types.get(container_reg) or known_types.get(container_reg)
                    if is_unknown_type(container_type):
                        container_type = None

                    field_info: Optional[ObjectField] = None
                    if isinstance(container_type, ObjectType):
                        field_info = container_type.fields.get(literal_key)

                    field_type_hint: Optional[RegorusType] = None
                    if field_info is not None and not is_unknown_type(field_info.type):
                        field_type_hint = field_info.type
                    else:
                        existing_hint = container_value.field_types.get(literal_key)
                        if existing_hint is not None and not is_unknown_type(existing_hint):
                            field_type_hint = existing_hint

                    target_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                    if is_unknown_type(target_type):
                        target_type = None
                    elif (
                        isinstance(target_type, PrimitiveType)
                        and target_type.kind is PrimitiveKind.BOOL
                        and isinstance(container_value, TypedObjectValue)
                        and (field_type_hint is None or is_unknown_type(field_type_hint))
                    ):
                        target_type = None

                    assigned_type: Optional[RegorusType]
                    if field_type_hint is not None:
                        assigned_type = field_type_hint
                    else:
                        assigned_type = target_type

                    existing_field = container_value.fields.get(literal_key)
                    if isinstance(existing_field, TypedObjectValue):
                        register_values[dest_reg] = existing_field
                        assigned_type = assigned_type or container_value.field_types.get(literal_key) or UNKNOWN
                        register_types[dest_reg] = assigned_type
                        if assigned_type is not UNKNOWN:
                            known_types[dest_reg] = assigned_type
                        else:
                            known_types.pop(dest_reg, None)
                        record_span()
                        continue

                    if isinstance(existing_field, TypedArrayValue):
                        register_values[dest_reg] = existing_field
                        assigned_type = assigned_type or container_value.field_types.get(literal_key) or UNKNOWN
                        register_types[dest_reg] = assigned_type
                        if assigned_type is not UNKNOWN:
                            known_types[dest_reg] = assigned_type
                        else:
                            known_types.pop(dest_reg, None)
                        record_span()
                        continue

                    if isinstance(assigned_type, ObjectType):
                        def build_subobject(_: str) -> TypedObjectValue:
                            return TypedObjectValue(f"{container_value.name}_{self._sanitize_span_name(literal_key) or 'obj'}")

                        subobject = container_value.ensure_subobject(literal_key, build_subobject)
                        self._populate_typed_object_field_types(subobject, assigned_type)
                        register_values[dest_reg] = subobject
                        register_types[dest_reg] = assigned_type
                        if assigned_type is not UNKNOWN:
                            known_types[dest_reg] = assigned_type
                        else:
                            known_types.pop(dest_reg, None)
                        record_span()
                        continue

                    if isinstance(assigned_type, ArrayType):
                        sanitized_field = self._sanitize_span_name(literal_key) or 'array'

                        def build_array(_: str) -> TypedArrayValue:
                            array_name = f"{container_value.name}_{sanitized_field}"
                            typed_array = TypedArrayValue(array_name)
                            typed_array.element_type = assigned_type.element_type
                            return typed_array

                        typed_array = container_value.ensure_array(literal_key, build_array)
                        typed_array.parent_object = container_value
                        if typed_array.element_type is None:
                            typed_array.element_type = assigned_type.element_type
                        container_value.field_types[literal_key] = assigned_type
                        candidate_objects: List[TypedObjectValue] = []
                        seen_ids: Set[int] = set()
                        for candidate in container_value.dynamic_candidates:
                            if id(candidate) not in seen_ids:
                                candidate_objects.append(candidate)
                                seen_ids.add(id(candidate))
                        for source_array in container_value.candidate_source_arrays:
                            for candidate in source_array.elements.values():
                                if isinstance(candidate, TypedObjectValue) and id(candidate) not in seen_ids:
                                    candidate_objects.append(candidate)
                                    seen_ids.add(id(candidate))
                        if candidate_objects:
                            candidate_arrays: List[TypedArrayValue] = []
                            for candidate_obj in candidate_objects:
                                candidate_field = candidate_obj.fields.get(literal_key)
                                if isinstance(candidate_field, TypedArrayValue) and candidate_field not in candidate_arrays:
                                    candidate_field.parent_object = candidate_obj
                                    candidate_arrays.append(candidate_field)
                            if candidate_arrays:
                                existing = list(getattr(typed_array, "dynamic_candidates", []))
                                existing.extend(arr for arr in candidate_arrays if arr not in existing)
                                typed_array.dynamic_candidates = existing
                        register_values[dest_reg] = typed_array
                        register_types[dest_reg] = assigned_type
                        if assigned_type is not UNKNOWN:
                            known_types[dest_reg] = assigned_type
                        else:
                            known_types.pop(dest_reg, None)
                        record_span()
                        continue

                    if assigned_type is None or assigned_type is UNKNOWN:
                        expected_kind = expected_kinds.get(dest_reg)
                        if expected_kind is PrimitiveKind.STRING:
                            assigned_type = PrimitiveType(PrimitiveKind.STRING)
                        elif expected_kind is PrimitiveKind.BOOL:
                            assigned_type = PrimitiveType(PrimitiveKind.BOOL)
                        elif expected_kind is PrimitiveKind.NUMBER:
                            assigned_type = PrimitiveType(PrimitiveKind.NUMBER)
                        else:
                            assigned_type = container_value.field_types.get(literal_key) or PrimitiveType(PrimitiveKind.STRING)

                    def build_symbol(_: str) -> z3.ExprRef:
                        return self._typed_object_field_symbol(rule, container_reg, literal_key, assigned_type)

                    field_expr = container_value.get_or_create_field(literal_key, build_symbol, assigned_type)
                    assign_expr(dest_reg, field_expr, assigned_type)
                    if isinstance(assigned_type, PrimitiveType) and assigned_type.kind is PrimitiveKind.STRING:
                        pending_set_element_expr = field_expr
                    else:
                        pending_set_element_expr = None
                    candidate_objects = []
                    seen_ids: Set[int] = set()
                    for candidate in container_value.dynamic_candidates:
                        if id(candidate) not in seen_ids:
                            candidate_objects.append(candidate)
                            seen_ids.add(id(candidate))
                    for source_array in container_value.candidate_source_arrays:
                        for candidate in source_array.elements.values():
                            if isinstance(candidate, TypedObjectValue) and id(candidate) not in seen_ids:
                                candidate_objects.append(candidate)
                                seen_ids.add(id(candidate))
                    if candidate_objects:
                        candidate_exprs: List[z3.ExprRef] = []
                        candidate_bindings: List[CandidateBinding] = []
                        for candidate_obj in candidate_objects:
                            candidate_field = candidate_obj.fields.get(literal_key)
                            if isinstance(candidate_field, z3.ExprRef) and candidate_field.sort() == field_expr.sort():
                                candidate_exprs.append(candidate_field)
                                candidate_bindings.append(CandidateBinding(expr=candidate_field, owner=candidate_obj))
                        if candidate_exprs:
                            self.solver.add(z3.Or(*(field_expr == candidate for candidate in candidate_exprs)))
                            self._register_candidate_bindings(field_expr, candidate_bindings)
                    record_span()
                    continue

                if opcode == "ObjectCreate":
                    params_index = args[0] if args else None
                    if params_index is None:
                        raise ValueError("ObjectCreate missing params index for typed conversion")
                    params_list = getattr(self.program, "object_create_params", [])
                    if params_index >= len(params_list):
                        raise IndexError(f"ObjectCreate params_index {params_index} out of range for typed conversion")
                    params = params_list[params_index]
                    dest_reg = params.get("dest")
                    if dest_reg is None:
                        raise ValueError("ObjectCreate parameters missing destination register")

                    dest_type_hint = register_types.get(dest_reg) or known_types.get(dest_reg)
                    resolved_object_type = self._resolve_object_type(dest_type_hint)
                    if resolved_object_type is None:
                        resolved_object_type = self._object_type_from_object_create_params(params)
                    if resolved_object_type is None:
                        resolved_object_type = ObjectType({})
                    dest_type = resolved_object_type

                    obj_name = f"{rule.name.replace('.', '_')}_r{dest_reg}_objcreate"
                    typed_obj = TypedObjectValue(obj_name)
                    register_values[dest_reg] = typed_obj
                    register_types[dest_reg] = dest_type
                    known_types[dest_reg] = dest_type
                    self._populate_typed_object_field_types(typed_obj, dest_type)

                    def assign_field_value(key: str, value_reg: Optional[int], literal_value: Optional[Any] = None) -> None:
                        field_info = dest_type.fields.get(key)
                        field_type = field_info.type if field_info is not None else None

                        if literal_value is not None:
                            expr = self._literal_to_typed_expr(literal_value, field_type)
                            typed_obj.set_field_expr(key, expr, field_type)
                            return

                        if value_reg is None:
                            raise ValueError("Field assignment requires a source register or literal")

                        reg_value = register_values.get(value_reg)
                        if isinstance(reg_value, TypedObjectValue):
                            typed_obj.fields[key] = reg_value
                            if field_type is not None:
                                typed_obj.field_types[key] = field_type
                            return

                        if isinstance(reg_value, TypedSetValue):
                            expr = self._ensure_typed_set_symbol(reg_value)
                            assigned_type = field_type
                            if assigned_type is None or assigned_type is UNKNOWN:
                                assigned_type = SetType(reg_value.element_type or UNKNOWN)
                            typed_obj.set_field_expr(key, expr, assigned_type)
                            return

                        if isinstance(reg_value, TypedArrayValue):
                            assigned_type = field_type
                            if assigned_type is None or assigned_type is UNKNOWN:
                                assigned_type = ArrayType(reg_value.element_type or UNKNOWN)
                            typed_obj.set_field_value(key, reg_value, assigned_type)
                            return

                        value_expr = ensure_register_expr(value_reg)
                        if isinstance(value_expr, z3.ExprRef) and z3.is_const(value_expr):
                            placeholder_set = self._typed_set_placeholders.get(value_expr.decl().name())
                            if placeholder_set is not None:
                                assigned_type = field_type
                                if assigned_type is None or assigned_type is UNKNOWN:
                                    assigned_type = SetType(placeholder_set.element_type or UNKNOWN)
                                typed_obj.set_field_expr(key, value_expr, assigned_type)
                                return
                            placeholder_array = self._typed_array_placeholders.get(value_expr.decl().name())
                            if placeholder_array is not None:
                                assigned_type = field_type
                                if assigned_type is None or assigned_type is UNKNOWN:
                                    assigned_type = ArrayType(placeholder_array.element_type or UNKNOWN)
                                placeholder_array.parent_object = typed_obj
                                typed_obj.set_field_value(key, placeholder_array, assigned_type)
                                return
                        typed_obj.set_field_expr(key, value_expr, field_type)

                    template_idx = params.get("template_literal_idx")
                    if template_idx is not None:
                        if template_idx >= len(self.program.literals):
                            raise IndexError(f"Template literal index {template_idx} out of range for typed ObjectCreate")
                        template_literal = self.program.literals[template_idx]
                        if isinstance(template_literal, dict):
                            for key, value in template_literal.items():
                                key_str = str(key)
                                if isinstance(value, str) and value == "<undefined>":
                                    continue
                                assign_field_value(key_str, None, literal_value=value)
                        elif template_literal is not None:
                            raise NotImplementedError("Typed ObjectCreate supports dict template literals only")

                    literal_fields = params.get("literal_key_fields") or []
                    for entry in literal_fields:
                        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                            raise ValueError("Malformed literal_key_fields entry in typed ObjectCreate")
                        key_idx, value_reg = entry
                        if key_idx >= len(self.program.literals):
                            raise IndexError(f"Literal key index {key_idx} out of range for typed ObjectCreate")
                        key_literal = self.program.literals[key_idx]
                        if not isinstance(key_literal, str):
                            raise NotImplementedError("Typed ObjectCreate supports string literal keys only")
                        assign_field_value(key_literal, value_reg)

                    dynamic_fields = params.get("fields") or []
                    if dynamic_fields:
                        raise NotImplementedError("Typed ObjectCreate does not yet support dynamic key fields")

                    record_span()
                    continue

                if opcode == "SetCreate":
                    params_index = args[0] if args else None
                    if params_index is None:
                        raise ValueError("SetCreate missing params index for typed conversion")
                    params_list = getattr(self.program, "set_create_params", [])
                    if params_index >= len(params_list):
                        raise IndexError(f"SetCreate params_index {params_index} out of range for typed conversion")
                    params = params_list[params_index]
                    dest_reg = params.get("dest")
                    if dest_reg is None:
                        raise ValueError("SetCreate parameters missing destination register")

                    dest_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                    set_type = self._resolve_set_type(dest_type)
                    if set_type is None:
                        element_type: RegorusType = UNKNOWN
                        if isinstance(dest_type, RegorusType) and dest_type is not UNKNOWN and not isinstance(dest_type, UnionType):
                            element_type = dest_type
                        set_type = SetType(element_type)

                    typed_set = self._create_typed_set_value(rule, dest_reg, set_type)
                    typed_set.element_type = set_type.element_type
                    register_values[dest_reg] = typed_set
                    register_types[dest_reg] = set_type
                    if set_type.element_type is not UNKNOWN:
                        known_types[dest_reg] = set_type
                    else:
                        known_types.pop(dest_reg, None)

                    for element_reg in params.get("elements", []) or []:
                        element_value = register_values.get(element_reg)
                        if isinstance(element_value, (TypedObjectValue, TypedSetValue)):
                            typed_set.add_element(element_value, z3.BoolVal(True))
                            continue
                        element_expr = ensure_register_expr(element_reg)
                        typed_set.add_element(element_expr, z3.BoolVal(True))

                    record_span()
                    continue

                if opcode == "BuiltinCall":
                    params_index = args[0] if args else None
                    builtin_name, call_params = self._get_builtin_call_metadata(params_index)
                    if call_params is None:
                        raise ValueError("BuiltinCall parameters not found for typed conversion")
                    dest_reg = call_params.get("dest")
                    if dest_reg is None:
                        raise ValueError("BuiltinCall parameters missing destination register")
                    raw_args = call_params.get("args") or []
                    num_args = call_params.get("num_args")
                    arg_regs: List[int] = []
                    if isinstance(num_args, int) and num_args >= 0:
                        arg_regs = [raw_args[i] for i in range(min(num_args, len(raw_args)))]
                    else:
                        arg_regs = list(raw_args)

                    result_expr, result_type = self._typed_evaluate_builtin(
                        rule,
                        builtin_name,
                        dest_reg,
                        arg_regs,
                        register_values,
                        register_types,
                        known_types,
                    )

                    assign_expr(dest_reg, result_expr, result_type)
                    record_span()
                    continue

                if opcode == "LoopStart":
                    params_index = args[0] if args else None
                    if params_index is None:
                        raise ValueError("LoopStart missing params index for typed conversion")
                    params_list = getattr(self.program, "loop_params", [])
                    if params_index >= len(params_list):
                        raise IndexError(
                            f"LoopStart params_index {params_index} out of range for typed conversion"
                        )
                    loop_params = params_list[params_index]

                    collection_reg = loop_params.get("collection")
                    value_reg = loop_params.get("value_reg")
                    key_reg = loop_params.get("key_reg")
                    result_reg = loop_params.get("result_reg")

                    typed_collection_array: Optional[TypedArrayValue] = None
                    original_collection_value = register_values.get(collection_reg) if collection_reg is not None else None
                    collection_expr: Optional[z3.ExprRef] = None

                    if collection_reg is not None:
                        collection_expr = ensure_register_expr(collection_reg)
                        if isinstance(original_collection_value, (TypedArrayValue, TypedObjectValue, TypedSetValue)):
                            register_values[collection_reg] = original_collection_value

                    if collection_reg is not None:
                        if isinstance(original_collection_value, TypedArrayValue):
                            typed_collection_array = original_collection_value
                        elif isinstance(original_collection_value, z3.ExprRef) and z3.is_app(original_collection_value):
                            placeholder = self._typed_array_placeholders.get(original_collection_value.decl().name()) if self._typed_array_placeholders else None
                            if isinstance(placeholder, TypedArrayValue):
                                typed_collection_array = placeholder
                                register_values[collection_reg] = placeholder
                        elif collection_expr is not None and z3.is_app(collection_expr):
                            placeholder = self._typed_array_placeholders.get(collection_expr.decl().name()) if self._typed_array_placeholders else None
                            if isinstance(placeholder, TypedArrayValue):
                                typed_collection_array = placeholder
                                register_values[collection_reg] = placeholder

                    collection_type = register_types.get(collection_reg) or known_types.get(collection_reg)

                    element_type: Optional[RegorusType] = None
                    key_type: Optional[RegorusType] = None
                    result_type: Optional[RegorusType] = None

                    if isinstance(collection_type, ArrayType):
                        element_type = collection_type.element_type
                        key_type = PrimitiveType(PrimitiveKind.NUMBER)
                    elif isinstance(collection_type, SetType):
                        element_type = collection_type.element_type
                        key_type = collection_type.element_type if collection_type.element_type is not UNKNOWN else None
                    elif isinstance(collection_type, ObjectType):
                        result_type = collection_type
                        key_type = PrimitiveType(PrimitiveKind.STRING)
                        element_type = collection_type.additional or UNKNOWN

                    def update_register_type(reg_index: Optional[int], reg_type: Optional[RegorusType], label: str) -> None:
                        if reg_index is None:
                            return
                        if reg_type is None or reg_type is UNKNOWN:
                            register_types[reg_index] = UNKNOWN
                            known_types.pop(reg_index, None)
                        else:
                            register_types[reg_index] = reg_type
                            if reg_type is not UNKNOWN:
                                known_types[reg_index] = reg_type
                            else:
                                known_types.pop(reg_index, None)

                        if reg_type is None or isinstance(reg_type, PrimitiveType) or isinstance(reg_type, NumberLiteral):
                            ensure_register_expr(reg_index)
                        else:
                            ensure_composite_register(reg_index, label)

                    update_register_type(value_reg, element_type, "loop_value")
                    update_register_type(key_reg, key_type, "loop_key")
                    update_register_type(result_reg, result_type, "loop_result")

                    if (
                        collection_reg is not None
                        and value_reg is not None
                        and isinstance(collection_type, ArrayType)
                        and typed_collection_array is not None
                    ):
                        element_type_hint = element_type
                        if element_type_hint is None or is_unknown_type(element_type_hint):
                            array_hint = getattr(typed_collection_array, "element_type", None)
                            if array_hint is not None and not is_unknown_type(array_hint):
                                element_type_hint = array_hint

                        if element_type_hint is None:
                            element_type_hint = UNKNOWN

                        def loop_dynamic_builder(_: str) -> Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue]:
                            base_label = f"loop_value_p{params_index}_r{value_reg}"
                            sanitized = self._sanitize_span_name(base_label) or "loop"
                            if isinstance(element_type_hint, ObjectType):
                                element_name = f"{typed_collection_array.name}_{sanitized}_obj"
                                typed_obj = TypedObjectValue(element_name)
                                self._populate_typed_object_field_types(typed_obj, element_type_hint)
                                return typed_obj
                            if isinstance(element_type_hint, ArrayType):
                                element_name = f"{typed_collection_array.name}_{sanitized}_array"
                                typed_arr = TypedArrayValue(element_name)
                                typed_arr.element_type = element_type_hint.element_type
                                return typed_arr
                            if typed_collection_array is None:
                                raise TypeError("LoopStart requires resolved typed array for dynamic element")
                            return self._typed_array_dynamic_element_symbol(
                                typed_collection_array,
                                sanitized,
                                element_type_hint,
                            )

                        element_label = f"loop_value_p{params_index}_r{value_reg}"
                        element_value = typed_collection_array.ensure_dynamic_element(
                            element_label,
                            loop_dynamic_builder,
                            element_type_hint,
                        )

                        if isinstance(element_value, TypedObjectValue):
                            register_values[value_reg] = element_value
                            candidate_objects = [
                                obj for obj in typed_collection_array.elements.values() if isinstance(obj, TypedObjectValue)
                            ]
                            if candidate_objects:
                                element_value.dynamic_candidates = candidate_objects
                            if typed_collection_array not in element_value.candidate_source_arrays:
                                element_value.candidate_source_arrays.append(typed_collection_array)
                        elif isinstance(element_value, TypedArrayValue):
                            register_values[value_reg] = element_value
                            candidate_arrays = [
                                arr for arr in typed_collection_array.elements.values() if isinstance(arr, TypedArrayValue)
                            ]
                            if candidate_arrays:
                                element_value.dynamic_candidates = candidate_arrays
                        elif isinstance(element_value, TypedSetValue):
                            register_values[value_reg] = element_value
                        elif isinstance(element_value, z3.ExprRef):
                            assign_expr(value_reg, element_value, element_type_hint)
                            candidate_exprs: List[z3.ExprRef] = []
                            for concrete in typed_collection_array.elements.values():
                                if isinstance(concrete, z3.ExprRef) and concrete.sort() == element_value.sort():
                                    candidate_exprs.append(concrete)
                            for candidate_array in getattr(typed_collection_array, "dynamic_candidates", []):
                                if not isinstance(candidate_array, TypedArrayValue):
                                    continue
                                for concrete in candidate_array.elements.values():
                                    if isinstance(concrete, z3.ExprRef) and concrete.sort() == element_value.sort():
                                        candidate_exprs.append(concrete)
                            if candidate_exprs:
                                self.solver.add(z3.Or(*(element_value == candidate for candidate in candidate_exprs)))
                        else:
                            raise TypeError("Unsupported dynamic array element type for LoopStart value register")

                    loop_candidates = self._enumerate_array_candidates(typed_collection_array)
                    parent_index: Optional[int] = None
                    parent_object = getattr(typed_collection_array, "parent_object", None) if typed_collection_array is not None else None
                    if parent_object is not None:
                        for idx in range(len(loop_context_stack) - 1, -1, -1):
                            parent_candidates = loop_context_stack[idx].get("candidates") or []
                            if any(binding.expr is parent_object for binding in parent_candidates):
                                parent_index = idx
                                break

                    loop_context_stack.append({
                        "value_reg": value_reg,
                        "collection_reg": collection_reg,
                        "dynamic_value": element_value,
                        "typed_array": typed_collection_array,
                        "candidates": loop_candidates,
                        "parent_index": parent_index,
                    })

                    record_span()
                    continue

                if opcode == "Move":
                    src_reg, dest_reg = args
                    source_value = register_values.get(src_reg)
                    if source_value is None:
                        source_value = ensure_register_expr(src_reg)
                    register_values[dest_reg] = source_value
                    if src_reg in register_types:
                        register_types[dest_reg] = register_types[src_reg]
                    elif src_reg in known_types:
                        register_types[dest_reg] = known_types[src_reg]
                    if dest_reg in register_types:
                        if register_types[dest_reg] is not UNKNOWN:
                            known_types[dest_reg] = register_types[dest_reg]
                        else:
                            known_types.pop(dest_reg, None)
                    record_span()
                    continue

                if opcode == "Eq":
                    left_reg, right_reg, dest_reg = args
                    left_kind_hint = (
                        expected_kinds.get(left_reg)
                        or self._primitive_kind_from_type(register_types.get(left_reg) or known_types.get(left_reg))
                    )
                    right_kind_hint = (
                        expected_kinds.get(right_reg)
                        or self._primitive_kind_from_type(register_types.get(right_reg) or known_types.get(right_reg))
                    )
                    left_type = register_types.get(left_reg) or known_types.get(left_reg)
                    right_type = register_types.get(right_reg) or known_types.get(right_reg)
                    left_value = register_values.get(left_reg)
                    right_value = register_values.get(right_reg)

                    if isinstance(left_value, TypedObjectValue) or isinstance(right_value, TypedObjectValue):
                        if not isinstance(left_value, TypedObjectValue) or not isinstance(right_value, TypedObjectValue):
                            raise TypeError(
                                f"Typed object equality requires both operands to be objects in {rule.name}: "
                                f"r{left_reg} is {type(left_value).__name__}, r{right_reg} is {type(right_value).__name__}"
                            )
                        eq_expr = self._typed_object_equality(left_value, right_value, left_type, right_type)
                    else:
                        if left_kind_hint is None and right_kind_hint is not None:
                            left_kind_hint = right_kind_hint
                        if right_kind_hint is None and left_kind_hint is not None:
                            right_kind_hint = left_kind_hint

                        if left_kind_hint is None or right_kind_hint is None:
                            raise TypeError(
                                f"Eq between r{left_reg} (type: {left_type}) and r{right_reg} (type: {right_type}) in {rule.name} "
                                f"lacks resolved primitive type. Cannot perform typed equality without type information."
                            )

                        if left_kind_hint is not right_kind_hint:
                            raise TypeError(
                                f"Eq between r{left_reg} ({left_kind_hint.value}) and r{right_reg} ({right_kind_hint.value}) in {rule.name} "
                                f"compares mismatched primitive kinds. Typed equality requires compatible types."
                            )

                        left_type = refine_register_type(left_reg, left_kind_hint)
                        right_type = refine_register_type(right_reg, right_kind_hint)
                        left_expr = ensure_register_expr(left_reg)
                        right_expr = ensure_register_expr(right_reg)
                        left_expr, right_expr = self._align_typed_operands(left_expr, right_expr, left_type, right_type)
                        try:
                            eq_expr = left_expr == right_expr
                        except z3.Z3Exception as exc:
                            print(
                                f"[typed-debug] equality sort mismatch in {rule.name}: "
                                f"r{left_reg} ({left_expr.sort()}) vs r{right_reg} ({right_expr.sort()})"
                            )
                            print(
                                f"[typed-debug] types: left={left_type}, right={right_type}, "
                                f"kinds: left={left_kind_hint}, right={right_kind_hint}"
                            )
                            raise
                    assign_expr(dest_reg, eq_expr, PrimitiveType(PrimitiveKind.BOOL))
                    record_span()
                    continue

                if opcode == "SetAdd":
                    set_reg, value_reg = args
                    current_value = register_values.get(set_reg)
                    if not isinstance(current_value, TypedSetValue):
                        raw_set_type = register_types.get(set_reg) or known_types.get(set_reg)
                        set_type = self._resolve_set_type(raw_set_type)
                        if set_type is None:
                            inferred_element = register_types.get(value_reg) or known_types.get(value_reg) or UNKNOWN
                            if not isinstance(inferred_element, RegorusType) or inferred_element is UNKNOWN:
                                inferred_element = UNKNOWN
                            set_type = SetType(inferred_element)
                        typed_set = self._create_typed_set_value(rule, set_reg, set_type)
                        typed_set.element_type = set_type.element_type
                        register_values[set_reg] = typed_set
                        register_types[set_reg] = set_type
                        if set_type.element_type is not UNKNOWN:
                            known_types[set_reg] = set_type
                        else:
                            known_types.pop(set_reg, None)
                        current_value = typed_set

                    typed_set = current_value
                    element_added = False
                    element_value = register_values.get(value_reg)
                    element_expr: Optional[z3.ExprRef] = None
                    element_expr_source_is_pending = False
                    if pending_set_element_expr is not None:
                        element_expr = pending_set_element_expr
                        pending_set_element_expr = None
                        if not isinstance(element_expr, z3.ExprRef):
                            element_expr = ensure_register_expr(value_reg)
                        element_expr_source_is_pending = True
                    elif isinstance(element_value, (TypedObjectValue, TypedSetValue)):
                        typed_set.add_element(element_value, current_guard_expr)
                        element_added = True
                    else:
                        element_expr = ensure_register_expr(value_reg)

                    if element_expr is not None:
                        try_expand = self._expand_set_add_candidates(typed_set, current_guard_expr, element_expr)
                    else:
                        try_expand = False

                    if try_expand:
                        element_added = True
                        if element_expr_source_is_pending:
                            refined_element_type = PrimitiveType(PrimitiveKind.STRING)
                            current_set_type = self._resolve_set_type(register_types.get(set_reg))
                            refined_set_type = SetType(
                                refined_element_type,
                                current_set_type.size_range if current_set_type is not None else None,
                            )
                            register_types[set_reg] = refined_set_type
                            typed_set.element_type = refined_element_type
                            known_types[set_reg] = refined_set_type
                    elif element_expr is not None:
                        typed_set.add_element(element_expr, current_guard_expr)
                        if element_expr_source_is_pending:
                            refined_element_type = PrimitiveType(PrimitiveKind.STRING)
                            current_set_type = self._resolve_set_type(register_types.get(set_reg))
                            refined_set_type = SetType(
                                refined_element_type,
                                current_set_type.size_range if current_set_type is not None else None,
                            )
                            register_types[set_reg] = refined_set_type
                            typed_set.element_type = refined_element_type
                            known_types[set_reg] = refined_set_type
                        element_added = True

                    current_set_type = self._resolve_set_type(register_types.get(set_reg))
                    value_type = register_types.get(value_reg) or known_types.get(value_reg)
                    if current_set_type is not None and current_set_type.element_type is UNKNOWN and isinstance(value_type, RegorusType) and value_type is not UNKNOWN:
                        refined_type = SetType(value_type, current_set_type.size_range)
                        register_types[set_reg] = refined_type
                        typed_set.element_type = refined_type.element_type
                        known_types[set_reg] = refined_type

                    if element_added:
                        # Size constraints are derived from guard expressions during
                        # collection finalization. Adding an explicit lower bound based
                        # on the raw element count over-constrains the solver (especially
                        # when candidate expansions introduce many conditional elements).
                        # The finalization pass already enforces:
                        #   size_symbol == Σ If(guard_i, 1, 0)
                        # which naturally covers unconditional elements while allowing the
                        # solver to pick any subset of guarded combinations. Avoid adding
                        # an additional lower bound here so policies can require specific
                        # cardinalities (like exactly four telnet servers).
                        self._mark_typed_collections_dirty()
                        self._ensure_typed_set_size_symbol(typed_set)

                    pending_set_element_expr = None

                    record_span()
                    continue

                if opcode == "ObjectSet":
                    obj_reg, key_reg, value_reg = args
                    obj_value = register_values.get(obj_reg)
                    raw_obj_type = register_types.get(obj_reg) or known_types.get(obj_reg)
                    object_type = self._resolve_object_type(raw_obj_type)
                    if object_type is None:
                        raise TypeError(
                            f"ObjectSet expects object type for r{obj_reg} in {rule.name}, found {raw_obj_type}"
                        )

                    if not isinstance(obj_value, TypedObjectValue):
                        obj_name = f"{rule.name.replace('.', '_')}_r{obj_reg}_partial"
                        obj_value = TypedObjectValue(obj_name)
                        self._populate_typed_object_field_types(obj_value, object_type)
                        register_values[obj_reg] = obj_value

                    key_value = register_values.get(key_reg)
                    if not isinstance(key_value, z3.ExprRef):
                        key_value = ensure_register_expr(key_reg)

                    key_literal: Optional[str] = None
                    try:
                        simplified_key = z3.simplify(key_value)
                    except z3.Z3Exception:
                        simplified_key = key_value
                    if isinstance(simplified_key, z3.ExprRef) and z3.is_string_value(simplified_key):
                        key_literal = simplified_key.as_string()
                    if key_literal is None and isinstance(key_value, z3.ExprRef) and z3.is_string_value(key_value):
                        key_literal = key_value.as_string()
                    if key_literal is None:
                        key_literal = f"dynamic_{key_reg}"

                    field_info = object_type.fields.get(key_literal)
                    field_type = field_info.type if field_info is not None else None

                    value_entry = register_values.get(value_reg)
                    if isinstance(value_entry, TypedObjectValue):
                        obj_value.set_field_value(key_literal, value_entry, field_type)
                    elif isinstance(value_entry, TypedSetValue):
                        expr = self._ensure_typed_set_symbol(value_entry)
                        assigned_type = field_type
                        if assigned_type is None or assigned_type is UNKNOWN:
                            assigned_type = SetType(value_entry.element_type or UNKNOWN)
                        obj_value.set_field_expr(key_literal, expr, assigned_type)
                    elif isinstance(value_entry, TypedArrayValue):
                        value_entry.parent_object = obj_value
                        obj_value.set_field_value(key_literal, value_entry, field_type)
                    else:
                        value_expr = ensure_register_expr(value_reg)
                        assigned_type = field_type
                        if isinstance(value_expr, z3.ExprRef) and z3.is_const(value_expr):
                            placeholder_set = self._typed_set_placeholders.get(value_expr.decl().name())
                            if placeholder_set is not None:
                                if assigned_type is None or assigned_type is UNKNOWN:
                                    assigned_type = SetType(placeholder_set.element_type or UNKNOWN)
                        obj_value.set_field_expr(key_literal, value_expr, assigned_type)

                    register_types[obj_reg] = object_type
                    known_types[obj_reg] = object_type
                    record_span()
                    continue

                if opcode == "AssertCondition":
                    # Rego AssertCondition semantics:
                    # - Treats false and undefined as failure
                    # - Treats all other values (true, strings, numbers, objects, etc.) as success
                    condition_reg = args[0]
                    condition_type = register_types.get(condition_reg) or known_types.get(condition_reg)
                    condition_kind = self._primitive_kind_from_type(condition_type)
                    
                    # For boolean types, use the boolean value directly
                    if condition_kind is PrimitiveKind.BOOL:
                        condition_expr = ensure_register_expr(condition_reg)
                        if condition_expr.sort().kind() != z3.Z3_BOOL_SORT:
                            raise TypeError(f"AssertCondition on boolean register produced non-boolean expression: {condition_expr.sort()}")
                    else:
                        # For non-boolean types in typed mode:
                        # The presence of a typed value (string, number, object) means it's defined and truthy
                        # So the assertion always succeeds (returns true)
                        # This matches Rego semantics where 'x' (where x is "string") succeeds,
                        # 'x' (where x is 5) succeeds, etc.
                        condition_expr = z3.BoolVal(True)
                    
                    # Chain conditions: each new condition is ANDed with the previous guard
                    # This avoids duplicating constraints and ensures proper sequencing
                    accumulated_asserts.append(condition_expr)
                    if len(accumulated_asserts) == 1:
                        current_guard_expr = condition_expr
                    else:
                        # Chain: new_guard = old_guard AND new_condition
                        current_guard_expr = z3.And(current_guard_expr, condition_expr)
                    record_span(current_guard_expr)
                    continue

                if opcode in {"Add", "Sub", "Mul", "Div"}:
                    left_reg, right_reg, dest_reg = args
                    left_type = register_types.get(left_reg) or known_types.get(left_reg)
                    right_type = register_types.get(right_reg) or known_types.get(right_reg)
                    left_expr = ensure_register_expr(left_reg)
                    right_expr = ensure_register_expr(right_reg)
                    left_expr, right_expr = self._align_typed_operands(
                        left_expr,
                        right_expr,
                        left_type,
                        right_type,
                        force_numeric=True,
                    )

                    if opcode == "Add":
                        result_expr = left_expr + right_expr
                    elif opcode == "Sub":
                        result_expr = left_expr - right_expr
                    elif opcode == "Mul":
                        result_expr = left_expr * right_expr
                    else:
                        result_expr = left_expr / right_expr

                    result_type = register_types.get(dest_reg) or known_types.get(dest_reg)
                    if not isinstance(result_type, PrimitiveType) or result_type.kind is not PrimitiveKind.NUMBER:
                        if not isinstance(result_type, NumberLiteral):
                            result_type = PrimitiveType(PrimitiveKind.NUMBER)
                    assign_expr(dest_reg, result_expr, result_type)
                    record_span()
                    continue

                if opcode in {"Gt", "Ge", "Lt", "Le"}:
                    left_reg, right_reg, dest_reg = args
                    left_type = register_types.get(left_reg) or known_types.get(left_reg)
                    right_type = register_types.get(right_reg) or known_types.get(right_reg)
                    
                    # Validate that we have numeric types for comparison
                    left_kind = self._primitive_kind_from_type(left_type)
                    right_kind = self._primitive_kind_from_type(right_type)
                    
                    if left_kind is None or right_kind is None:
                        raise TypeError(
                            f"{opcode} comparison between r{left_reg} (type: {left_type}) and r{right_reg} (type: {right_type}) "
                            f"in {rule.name} requires numeric types. Cannot perform typed comparison without type information."
                        )
                    
                    if left_kind is not PrimitiveKind.NUMBER or right_kind is not PrimitiveKind.NUMBER:
                        raise TypeError(
                            f"{opcode} comparison between r{left_reg} ({left_kind.value if left_kind else 'unknown'}) "
                            f"and r{right_reg} ({right_kind.value if right_kind else 'unknown'}) in {rule.name} "
                            f"requires numeric types for comparison."
                        )
                    
                    left_expr = ensure_register_expr(left_reg)
                    right_expr = ensure_register_expr(right_reg)
                    left_expr, right_expr = self._align_typed_operands(
                        left_expr,
                        right_expr,
                        left_type,
                        right_type,
                        force_numeric=True,
                    )

                    if opcode == "Gt":
                        comp_expr = left_expr > right_expr
                    elif opcode == "Ge":
                        comp_expr = left_expr >= right_expr
                    elif opcode == "Lt":
                        comp_expr = left_expr < right_expr
                    else:  # Le
                        comp_expr = left_expr <= right_expr

                    assign_expr(dest_reg, comp_expr, PrimitiveType(PrimitiveKind.BOOL))
                    record_span()
                    continue

                if opcode == "Not":
                    # Rego 'not' semantics: 
                    # - Returns true for undefined (value does not exist)
                    # - Returns true for false
                    # - Returns false for everything else (true, strings, numbers, objects, etc.)
                    operand_reg, dest_reg = args
                    operand_type = register_types.get(operand_reg) or known_types.get(operand_reg)
                    operand_kind = self._primitive_kind_from_type(operand_type)
                    
                    # For boolean types, use standard negation
                    if operand_kind is PrimitiveKind.BOOL:
                        operand_expr = ensure_register_expr(operand_reg)
                        not_expr = z3.Not(operand_expr)
                        assign_expr(dest_reg, not_expr, PrimitiveType(PrimitiveKind.BOOL))
                        record_span()
                        continue
                    
                    # For non-boolean types in typed mode:
                    # The presence of a non-boolean value means the operand is defined and truthy
                    # So 'not <non-boolean>' always returns false
                    # This matches Rego semantics where 'not "string"' is false, 'not 5' is false, etc.
                    not_expr = z3.BoolVal(False)
                    assign_expr(dest_reg, not_expr, PrimitiveType(PrimitiveKind.BOOL))
                    record_span()
                    continue

                if opcode == "CallRule":
                    callee_index, dest_reg = args
                    callee_registers = self._execute_rule_typed(callee_index, cache)
                    callee_result = callee_registers.get(0)
                    if callee_result is None:
                        raise ValueError(f"Typed callee rule {callee_index} did not produce a result")
                    register_values[dest_reg] = callee_result
                    callee_types = self._get_rule_type_map(callee_index)
                    callee_type = callee_types.get(0, UNKNOWN)
                    register_types[dest_reg] = callee_type
                    if callee_type is not UNKNOWN:
                        known_types[dest_reg] = callee_type
                    record_span()
                    continue

                if opcode == "LoopNext":
                    record_span()
                    continue

                if opcode == "LoopEnd":
                    if loop_context_stack:
                        loop_context_stack.pop()
                    record_span()
                    continue

                if opcode == "RuleInit":
                    result_reg = args[1] if len(args) > 1 else 0
                    result_type = register_types.get(result_reg) or known_types.get(result_reg)

                    if rule_kind_lower == "partialset":
                        set_type = self._resolve_set_type(result_type)
                        if set_type is None:
                            element_type: RegorusType = UNKNOWN
                            if isinstance(result_type, RegorusType) and result_type is not UNKNOWN and not isinstance(result_type, UnionType):
                                element_type = result_type
                            set_type = SetType(element_type)

                        typed_set = self._create_typed_set_value(rule, result_reg, set_type)
                        register_values[result_reg] = typed_set
                        register_types[result_reg] = set_type
                        if set_type.element_type is not UNKNOWN:
                            known_types[result_reg] = set_type
                        else:
                            known_types.pop(result_reg, None)

                    elif rule_kind_lower == "partialobject":
                        object_type = self._resolve_object_type(result_type) or ObjectType({})
                        obj_name = f"{rule.name.replace('.', '_')}_r{result_reg}_partial"
                        typed_obj = TypedObjectValue(obj_name)
                        self._populate_typed_object_field_types(typed_obj, object_type)
                        register_values[result_reg] = typed_obj
                        register_types[result_reg] = object_type
                        if object_type is not UNKNOWN:
                            known_types[result_reg] = object_type
                        else:
                            known_types.pop(result_reg, None)

                    else:
                        ensure_register_expr(result_reg)
                    record_span()
                    continue

                if opcode == "RuleReturn":
                    record_span()
                    break

                raise NotImplementedError(f"Typed conversion does not support opcode {opcode}")

            flush_pending_spans()

            # Final guard is the chained result of all assertions
            # Since we chain during evaluation, current_guard_expr already represents
            # the conjunction of all assertions in sequence
            if not accumulated_asserts:
                guard_expr = z3.BoolVal(True)
            else:
                # Use the chained guard expression directly
                guard_expr = current_guard_expr

            return register_values, register_types, known_types, guard_expr

        branch_results: List[Tuple[Dict[int, Any], Dict[int, RegorusType], Dict[int, RegorusType], z3.BoolRef]] = []
        for idx, body in enumerate(bodies):
            branch_results.append(evaluate_branch(body, idx))

        branch_guards: List[z3.BoolRef] = []
        branch_exprs: List[z3.ExprRef] = []

        result_type: Optional[RegorusType] = base_register_types.get(0)
        if result_type is None or result_type is UNKNOWN:
            for _, branch_types, branch_known, _ in branch_results:
                candidate = branch_types.get(0) or branch_known.get(0)
                if candidate is not None and candidate is not UNKNOWN:
                    result_type = candidate
                    break
        if result_type is None:
            result_type = UNKNOWN

        for branch_idx, (registers, _types, _known, guard_expr) in enumerate(branch_results):
            branch_guards.append(guard_expr)
            result_value = registers.get(0)
            if result_value is None:
                result_value = self._typed_fresh_symbol(rule, 0, result_type)
            elif not isinstance(result_value, z3.ExprRef):
                result_value = self._placeholder_for_typed_result(rule, branch_idx, result_value, result_type)
                registers[0] = result_value
            branch_exprs.append(result_value)

        representative_expr = next((expr for expr in branch_exprs if isinstance(expr, z3.ExprRef)), None)
        representative_sort = representative_expr.sort() if representative_expr is not None else None

        effective_guards: List[z3.BoolRef] = []
        prefix = z3.BoolVal(True)
        for guard in branch_guards:
            effective_guard = guard if z3.is_true(prefix) else z3.And(prefix, guard)
            effective_guards.append(effective_guard)
            prefix = z3.And(prefix, z3.Not(guard))

        if effective_guards:
            any_branch_taken = z3.Or(*effective_guards)
        else:
            any_branch_taken = z3.BoolVal(False)

        if self._rule_returns_boolean(rule):
            fallback_expr = z3.BoolVal(False)
        else:
            fallback_expr: Optional[z3.ExprRef] = None
            if result_type is not None and result_type is not UNKNOWN:
                try:
                    candidate = self._typed_fresh_symbol(rule, 0, result_type)
                except TypeError:
                    candidate = None
                else:
                    fallback_expr = candidate

            fallback_name = f"{rule.name.replace('.', '_')}_r0_fallback"

            def build_typed_set_placeholder(element_type: Optional[RegorusType]) -> z3.ExprRef:
                set_type = element_type if isinstance(element_type, SetType) else SetType(element_type or UNKNOWN)
                typed_set = self._create_typed_set_value(rule, 0, set_type, suffix="fallback")
                return self._ensure_typed_set_symbol(typed_set)

            if fallback_expr is None or (representative_sort is not None and fallback_expr.sort() != representative_sort):
                if representative_sort is not None:
                    if representative_sort == self._typed_set_result_sort:
                        element_type = result_type.element_type if isinstance(result_type, SetType) else UNKNOWN
                        fallback_expr = build_typed_set_placeholder(element_type)
                    elif representative_sort == self._typed_array_result_sort:
                        array_name = f"{fallback_name}_array"
                        typed_array = TypedArrayValue(array_name)
                        if isinstance(result_type, ArrayType):
                            typed_array.element_type = result_type.element_type
                        fallback_expr = self._ensure_typed_array_symbol(typed_array)
                    elif representative_sort == self._typed_object_result_sort:
                        placeholder_obj = TypedObjectValue(f"{fallback_name}_object")
                        expr = z3.Const(f"{fallback_name}_object", self._typed_object_result_sort)
                        self._typed_object_placeholders[expr.decl().name()] = placeholder_obj
                        fallback_expr = expr
                    else:
                        fallback_expr = z3.Const(fallback_name, representative_sort)
                else:
                    fallback_expr = z3.Bool(fallback_name)

        assert fallback_expr is not None
        final_result_expr = fallback_expr
        for guard_expr, branch_expr in reversed(list(zip(effective_guards, branch_exprs))):
            try:
                final_result_expr = z3.If(guard_expr, branch_expr, final_result_expr)
            except z3.Z3Exception:
                print("[typed-debug] guard sort:", guard_expr.sort())
                print("[typed-debug] branch sort:", branch_expr.sort())
                print("[typed-debug] fallback sort:", final_result_expr.sort())
                raise

        if len(branch_results) == 1:
            registers, final_types, _known, _guard_expr = branch_results[0]
            final_registers = dict(registers)
            final_registers[0] = final_result_expr
            cache[rule_index] = final_registers
            self._rule_register_type_cache[rule_index] = dict(final_types)
        else:
            cache[rule_index] = {0: final_result_expr}
            self._rule_register_type_cache[rule_index] = dict(base_register_types)

        self._rule_branch_activity[rule.name] = any_branch_taken
        return cache[rule_index]

    def _convert_to_z3_typed(self) -> None:
        if not self.program:
            raise ValueError("No RVM program loaded")

        self._typed_input_root = None
        self.typed_rule_registers = {}
        self._typed_object_placeholders = {}
        self._typed_set_placeholders = {}
        self._typed_set_symbol_counter = 0
        self._tracked_typed_sets = {}
        self._typed_array_placeholders = {}
        self._typed_array_symbol_counter = 0
        self._typed_array_length_counter = 0
        self._typed_collections_finalized = False
        cache: Dict[int, Dict[int, Any]] = {}

        for rule_index, rule in enumerate(self.program.rules):
            registers = self._execute_rule_typed(rule_index, cache)
            sanitized: Dict[int, z3.ExprRef] = {}

            for reg, value in registers.items():
                if isinstance(value, z3.ExprRef):
                    sanitized[reg] = value
                    continue

                if isinstance(value, TypedSetValue):
                    sanitized[reg] = self._ensure_typed_set_symbol(value)
                    continue

                if isinstance(value, TypedArrayValue):
                    sanitized[reg] = self._ensure_typed_array_symbol(value)
                    continue

                if isinstance(value, TypedObjectValue):
                    placeholder = z3.Const(
                        f"{rule.name.replace('.', '_')}_r{reg}_object",
                        self._typed_object_result_sort,
                    )
                    self._typed_object_placeholders[placeholder.decl().name()] = value
                    sanitized[reg] = placeholder
                    continue

            if 0 not in sanitized:
                reg_type = self._get_rule_type_map(rule_index).get(0, UNKNOWN)
                if isinstance(reg_type, ObjectType):
                    placeholder = z3.Const(
                        f"{rule.name.replace('.', '_')}_r0_object",
                        self._typed_object_result_sort,
                    )
                    obj_value = registers.get(0)
                    if isinstance(obj_value, TypedObjectValue):
                        self._typed_object_placeholders[placeholder.decl().name()] = obj_value
                    sanitized[0] = placeholder
                elif self._is_supported_typed_type(reg_type):
                    expr = self._typed_fresh_symbol(rule, 0, reg_type)
                    sanitized[0] = expr
                # else: leave it out if type is unsupported
            self.typed_rule_registers[rule_index] = sanitized

        entry_rule_index = self._get_entrypoint_rule_index()
        if entry_rule_index is not None:
            entry_registers = self.typed_rule_registers.get(entry_rule_index, {})
            entry_type_map = self._get_rule_type_map(entry_rule_index)
            self._typed_entrypoint_type = entry_type_map.get(0)
        else:
            entry_registers = {}
            self._typed_entrypoint_type = None

        dispatch_result = self._interpret_typed_dispatch(cache)
        if dispatch_result is None:
            dispatch_result = entry_registers.get(0)

        self._typed_entrypoint_expr = dispatch_result

    def _normalize_source_name(self, name: Optional[str]) -> str:
        if not name:
            return "<unknown>"
        try:
            return Path(name).as_posix()
        except Exception:
            return name

    def _resolve_span_source_alias(self, requested_source: str) -> Optional[str]:
        """Attempt to map a user-specified source path to one present in the program."""
        if not self.program:
            return None

        available_sources = getattr(self.program, "source_names", []) or []
        if requested_source in available_sources:
            return requested_source

        try:
            resolved_posix = Path(requested_source).expanduser().resolve(strict=False).as_posix()
        except Exception:
            resolved_posix = None

        if resolved_posix and resolved_posix in available_sources:
            return resolved_posix

        requested_basename = Path(requested_source).name
        basename_matches = [src for src in available_sources if Path(src).name == requested_basename]
        if len(basename_matches) == 1:
            return basename_matches[0]
        if len(basename_matches) > 1:
            # Prefer the longest absolute path to reduce ambiguity
            return max(basename_matches, key=len)

        suffix_matches = [src for src in available_sources if src.endswith(requested_source)]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
        if len(suffix_matches) > 1:
            return max(suffix_matches, key=len)

        return None

    def _sanitize_span_name(self, key: str) -> str:
        return ''.join(ch if ch.isalnum() else '_' for ch in key)

    def _parse_span_target(self, raw: str) -> List[SpanTarget]:
        """Parse span target(s) from string format.
        
        Supports:
        - Single line: "path:12"
        - Multiple lines: "path:12,17,22"
        - With column: "path:12:5"
        
        Returns a list of SpanTarget objects.
        """
        text = (raw or "").strip()
        if not text:
            raise ValueError("Span specifier cannot be empty")

        parts = text.rsplit(':', 2)
        if len(parts) < 2:
            raise ValueError(
                f"Span '{raw}' is invalid. Expected format 'path:line[,line,...]' or 'path:line:column'."
            )

        results: List[SpanTarget] = []
        
        if len(parts) == 3:
            # path:line:column format (single line only)
            path, line_str, column_str = parts
            column = int(column_str)
            line = int(line_str)
            if line < 1:
                raise ValueError(f"Line must be >= 1 in span '{raw}'")
            if column < 1:
                raise ValueError(f"Column must be >= 1 in span '{raw}'")
            
            normalized_source = self._normalize_source_name(path)
            results.append(SpanTarget(source=normalized_source, line=line, column=column))
        else:
            # path:line[,line,...] format (multiple lines supported)
            path, line_str = parts
            normalized_source = self._normalize_source_name(path)
            
            # Split by comma for multiple lines
            line_parts = line_str.split(',')
            for line_part in line_parts:
                line_part = line_part.strip()
                if not line_part:
                    continue
                line = int(line_part)
                if line < 1:
                    raise ValueError(f"Line must be >= 1 in span '{raw}' (found: {line})")
                results.append(SpanTarget(source=normalized_source, line=line, column=None))
        
        return results

    def _instruction_to_span_target(self, instruction: RVMInstruction) -> Optional[SpanTarget]:
        span = instruction.span
        if not span:
            return None

        source_name = span.get('source_name')
        if not source_name:
            return None

        line = span.get('line')
        if line is None:
            return None

        column = span.get('column')
        line_num = int(line)
        column_num = int(column) if column is not None else None

        return SpanTarget(
            source=self._normalize_source_name(source_name),
            line=line_num,
            column=column_num
        )

    @staticmethod
    def _span_matches(instruction_span: SpanTarget, requested: SpanTarget) -> bool:
        if instruction_span.source != requested.source:
            return False
        if instruction_span.line != requested.line:
            return False
        if requested.column is not None:
            return instruction_span.column == requested.column
        return True

    def set_cover_targets(self, requests: Iterable[str]):
        """Configure user-requested spans that must be satisfied."""
        self.cover_targets = []
        self._span_targets_by_instruction = {}
        self._span_hit_exprs = {}
        self._span_hit_flags = {}

        if not requests:
            return

        if not self.program:
            raise ValueError("RVM program must be loaded before span targets are set")

        parsed: List[SpanTarget] = []
        seen: Set[SpanTarget] = set()

        for raw in requests:
            targets = self._parse_span_target(raw)
            for target in targets:
                if target not in seen:
                    parsed.append(target)
                    seen.add(target)

        if not parsed:
            return

        original_targets = parsed
        resolved_targets: List[SpanTarget] = []
        alias_messages: List[Tuple[SpanTarget, SpanTarget]] = []

        for target in original_targets:
            resolved_source = self._resolve_span_source_alias(target.source)
            if resolved_source is not None:
                resolved_target = SpanTarget(source=resolved_source, line=target.line, column=target.column)
                if resolved_source != target.source:
                    alias_messages.append((target, resolved_target))
            else:
                resolved_target = target
            resolved_targets.append(resolved_target)

        for original, resolved in alias_messages:
            print(f"   Remapped coverage span {original.key()} -> {resolved.key()}")

        span_map: Dict[int, List[SpanTarget]] = {}
        matched_flags: List[bool] = [False] * len(resolved_targets)

        for idx, instruction in enumerate(self.program.instructions):
            instruction_span = self._instruction_to_span_target(instruction)
            if instruction_span is None:
                continue

            for target_index, resolved_target in enumerate(resolved_targets):
                if self._span_matches(instruction_span, resolved_target):
                    span_map.setdefault(idx, []).append(resolved_target)
                    matched_flags[target_index] = True

        missing = [original_targets[i] for i, was_matched in enumerate(matched_flags) if not was_matched]
        if missing:
            missing_str = ', '.join(target.key() for target in missing)
            raise ValueError(f"No instructions found for requested spans: {missing_str}")

        self.cover_targets = resolved_targets
        self._span_targets_by_instruction = span_map

    def _add_span_hit_expr(self, target: SpanTarget, expr: z3.BoolRef):
        if target not in self._span_hit_exprs:
            self._span_hit_exprs[target] = []
        self._span_hit_exprs[target].append(expr)

    def _finalize_span_targets(self):
        if not self.cover_targets:
            return

        solver = self.value_system.solver if self.value_system is not None else self.solver

        for target in self.cover_targets:
            exprs = self._span_hit_exprs.get(target, [])
            if not exprs:
                raise ValueError(
                    f"Span {target.key()} was requested but no execution path produced a guard expression for it."
                )

            if len(exprs) == 1:
                hit_expr = exprs[0]
            else:
                hit_expr = z3.Or(*exprs)

            flag_name = f"hit_{self._sanitize_span_name(target.key())}"
            if self.value_system is not None:
                flag = self.value_system._fresh_bool(flag_name)
            else:
                unique_name = f"{flag_name}_{len(self._span_hit_flags)}"
                flag = z3.Bool(unique_name)
            self._span_hit_flags[target] = flag
            solver.add(flag == hit_expr)
            solver.add(flag)
    
    def _extract_instruction_args(self, opcode: str, args_dict: Dict[str, Any]) -> List[Any]:
        """Extract instruction arguments from regorus format"""
        if opcode == "Load":
            return [args_dict['literal_idx'], args_dict['dest']]
        elif opcode == "LoadInput":
            return [args_dict['dest']]
        elif opcode == "LoadBool":
            return [args_dict['dest'], args_dict['value']]
        elif opcode == "Move":
            return [args_dict['src'], args_dict['dest']]
        elif opcode == "CallRule":
            return [args_dict['rule_index'], args_dict['dest']]
        elif opcode == "Return":
            return [args_dict['value']]
        elif opcode == "RuleInit":
            return [args_dict['rule_index'], args_dict['result_reg']]
        elif opcode == "RuleReturn":
            return []
        elif opcode == "IndexLiteral":
            return [args_dict['container'], args_dict['literal_idx'], args_dict['dest']]
        elif opcode == "Eq":
            return [args_dict['left'], args_dict['right'], args_dict['dest']]
        elif opcode == "Assert":
            return [args_dict['src']]
        elif opcode == "AssertCondition":
            return [args_dict['condition']]
        elif opcode == "ChainedIndex":
            return [args_dict['params_index']]
        elif opcode == "ObjectCreate":
            return [args_dict['params_index']]
        elif opcode == "Not":
            return [args_dict['operand'], args_dict['dest']]
        elif opcode in {"Add", "Sub", "Mul", "Div", "Mod",
                        "Equal", "NotEqual",
                        "And", "Or",
                        "ArrayGet", "ArrayLength",
                        "ObjectGet", "ObjectHasKey",
                        "SetContains",
                        "Gt", "Ge", "Lt", "Le"}:
            return [args_dict['left'], args_dict['right'], args_dict['dest']]
        elif opcode == "SetAdd":
            return [args_dict['set'], args_dict['value']]
        elif opcode == "ObjectSet":
            return [args_dict['obj'], args_dict['key'], args_dict['value']]
        else:
            # Generic extraction - convert dict values to list
            return list(args_dict.values())
    
    def convert_to_z3(self) -> z3.Solver:
        """Convert RVM program to Z3 constraints"""
        if not self.program:
            raise ValueError("No RVM program loaded")

        self.register_windows = {}
        self._span_hit_exprs = {target: [] for target in self.cover_targets}
        self._span_hit_flags = {}
        self._global_key_literals = set()
        self._rule_key_literals = {}
        self._key_constraint_asserted = False
        self._entrypoint_requirement_applied = False
        self._rule_branch_activity = {}

        if self._can_use_typed_conversion():
            self.value_system = None
            self.handler = None
            self._reset_solver()
            self._convert_to_z3_typed()
            self._finalize_span_targets()
            return self.solver

        handler = self._ensure_handler()
        solver = self.value_system.solver
        self.typed_rule_registers = {}

        # Process each rule using the legacy Value-based pipeline
        for rule in self.program.rules:
            self._convert_rule(rule)

        self._finalize_span_targets()
        return solver

    def _assert_global_key_constraint(self):
        """Add a global constraint restricting object keys to observed literals."""
        if self._key_constraint_asserted:
            return

        if not self._global_key_literals:
            return

        global_literals = sorted(self._global_key_literals)
        if not global_literals:
            return

        print(f"   Key universe: {global_literals}")

        tracked_objects = self.value_system.get_tracked_objects()
        if not tracked_objects:
            self._key_constraint_asserted = True
            return

        for obj_expr in tracked_objects:
            object_hints = self.value_system.get_object_key_hints(obj_expr)
            allowed_literals = sorted(object_hints) if object_hints else global_literals
            if not allowed_literals:
                continue

            key_var = z3.String(self.value_system._fresh_name('object_key_universe_key'))
            comparisons = [key_var == z3.StringVal(lit) for lit in allowed_literals]
            if len(comparisons) == 1:
                allowed = comparisons[0]
            else:
                allowed = z3.Or(*comparisons)

            trigger = self.value_system.object_has_key(obj_expr, key_var)
            self.value_system.set_object_allowed_keys(obj_expr, allowed_literals)
            self.value_system.solver.add(
                z3.ForAll(
                    [key_var],
                    z3.Implies(trigger, allowed)
                )
            )
            self.value_system.solver.add(self.value_system.is_object(obj_expr))

        self._key_constraint_asserted = True

    def _apply_entrypoint_requirement(self):
        """Apply the requested entrypoint outcome constraint, if any."""
        if self._entrypoint_requirement_applied:
            return

        requirement = (getattr(self, "entrypoint_requirement", "any") or "any").lower()
        if requirement not in {"success", "failure"}:
            self._entrypoint_requirement_applied = True
            return

        if not self.program or not self.program.rules:
            raise ValueError("Cannot constrain entrypoint outcome without a loaded program")

        main_rule = self.program.rules[0]
        is_boolean_rule = self._rule_returns_boolean(main_rule)
        rule_kind = (main_rule.kind or "").lower()
        branch_activity = self._rule_branch_activity.get(main_rule.name)

        typed_mode = self.value_system is None
        solver = self.solver if typed_mode else self.value_system.solver

        if typed_mode:
            entry_expr = self._typed_entrypoint_expr
            entry_is_bool = (
                isinstance(self._typed_entrypoint_type, PrimitiveType)
                and self._typed_entrypoint_type.kind is PrimitiveKind.BOOL
            )

            conditions: List[z3.BoolRef] = []
            if requirement == "success":
                if branch_activity is not None:
                    conditions.append(branch_activity)
                if is_boolean_rule and entry_expr is not None and entry_is_bool:
                    conditions.append(entry_expr == z3.BoolVal(True))
            else:  # failure
                if branch_activity is not None:
                    conditions.append(z3.Not(branch_activity))
                elif is_boolean_rule and entry_expr is not None and entry_is_bool:
                    conditions.append(entry_expr == z3.BoolVal(False))

            if not conditions:
                raise ValueError("Cannot enforce entrypoint requirement in typed mode without guard information")

            for cond in conditions:
                solver.add(cond)
        else:
            window = self.register_windows.get(main_rule.name)
            if window is None:
                raise ValueError("Entrypoint register window not initialized")

            result_reg = window.get_register(0)

            if requirement == "success":
                if is_boolean_rule:
                    bool_true = z3.BoolVal(True)
                    self.value_system.solver.add(self.value_system.is_bool(result_reg))
                    witness = z3.Bool(self.value_system._fresh_name("entry_success_payload"))
                    solver.add(
                        z3.Exists(
                            [witness],
                            z3.And(
                                self.value_system.get_bool(result_reg) == witness,
                                witness == bool_true
                            )
                        )
                    )
                elif rule_kind in {"partialset", "partialobject"}:
                    if branch_activity is None:
                        raise ValueError("Branch activity for entrypoint rule was not recorded")
                    solver.add(branch_activity)
                else:
                    solver.add(z3.Not(self.value_system.is_undefined(result_reg)))
                    if branch_activity is not None:
                        solver.add(branch_activity)
            else:  # requirement == "failure"
                if is_boolean_rule:
                    bool_false = z3.BoolVal(False)
                    self.value_system.solver.add(self.value_system.is_bool(result_reg))
                    witness = z3.Bool(self.value_system._fresh_name("entry_failure_payload"))
                    solver.add(
                        z3.Exists(
                            [witness],
                            z3.And(
                                self.value_system.get_bool(result_reg) == witness,
                                witness == bool_false
                            )
                        )
                    )
                    if branch_activity is not None:
                        solver.add(z3.Not(branch_activity))
                elif rule_kind in {"partialset", "partialobject"}:
                    if branch_activity is None:
                        raise ValueError("Branch activity for entrypoint rule was not recorded")
                    solver.add(z3.Not(branch_activity))
                else:
                    solver.add(self.value_system.is_undefined(result_reg))
                    if branch_activity is not None:
                        solver.add(z3.Not(branch_activity))

        self._entrypoint_requirement_applied = True
    
    def _rule_returns_boolean(self, rule: RVMRule) -> bool:
        """Heuristically determine whether a rule's result is boolean."""
        cache_key = rule.name
        if cache_key in self._boolean_rule_cache:
            return self._boolean_rule_cache[cache_key]

        rule_kind = (rule.kind or "").lower()
        if rule_kind in {"partialset", "partial_set", "partialobject", "partial_object"}:
            self._boolean_rule_cache[cache_key] = False
            return False

        bool_opcodes = {"LoadBool", "LoadTrue", "LoadFalse"}

        rule_index = -1
        if self.program:
            try:
                rule_index = self.program.rules.index(rule)
            except ValueError:
                rule_index = -1

        is_bool_rule = False
        if self.program and rule_index >= 0:
            in_rule_block = False
            for instr in self.program.instructions:
                if instr.opcode == "RuleInit" and instr.args and instr.args[0] == rule_index:
                    in_rule_block = True
                    continue

                if in_rule_block:
                    if instr.opcode in bool_opcodes:
                        is_bool_rule = True
                        break
                    if instr.opcode == "RuleReturn":
                        in_rule_block = False

        self._boolean_rule_cache[cache_key] = is_bool_rule
        return is_bool_rule

    def _merge_partial_object_fields(
        self,
        rule_result: z3.ExprRef,
        branch_window: RegisterWindow,
        branch_guard: Optional[z3.BoolRef]
    ) -> None:
        """Merge object field assignments from a partial-object branch into the rule result."""

        branch_result = branch_window.get_register(0)
        branch_fields = list(branch_window.object_fields.get(0, []))

        if not branch_fields:
            for reg_index, fields in branch_window.object_fields.items():
                if reg_index == 0:
                    continue
                if branch_window.get_register(reg_index).eq(branch_result):
                    branch_fields.extend(fields)

        guard_expr = branch_guard if branch_guard is not None else z3.BoolVal(True)

        if not branch_fields:
            self.value_system.solver.add(
                z3.Implies(guard_expr, self.value_system.value_equal(rule_result, branch_result))
            )
            return

        self.value_system.solver.add(
            z3.Implies(guard_expr, self.value_system.is_object(rule_result))
        )

        aggregated_allowed = self.value_system.get_object_allowed_keys(rule_result) or set()

        for key_expr, value_expr in branch_fields:
            if z3.is_string_value(key_expr):
                key_literal = key_expr.as_string()
                self.value_system.note_object_key_literal(rule_result, key_literal)
                aggregated_allowed.add(key_literal)
            else:
                branch_allowed = self.value_system.get_object_allowed_keys(branch_result)
                if branch_allowed:
                    aggregated_allowed.update(branch_allowed)
                branch_hints = self.value_system.get_object_key_hints(branch_result)
                if branch_hints:
                    aggregated_allowed.update(branch_hints)

            has_key_expr = self.value_system.object_has_key(rule_result, key_expr)
            field_expr = self.value_system.object_get(rule_result, key_expr)

            self.value_system.solver.add(z3.Implies(guard_expr, has_key_expr))
            self.value_system.solver.add(
                z3.Implies(
                    guard_expr,
                    self.value_system.value_equal(field_expr, value_expr)
                )
            )

            self.value_system.note_object_nesting(rule_result, value_expr)

        if aggregated_allowed:
            self.value_system.set_object_allowed_keys(rule_result, aggregated_allowed)

    def _convert_rule(self, rule: RVMRule):
        """Convert a single rule to Z3 constraints"""
        # Create a primary register window that represents the aggregated
        # result for this rule (used during extraction)
        global_window = self._get_or_create_rule_window(rule)
        rule_kind = rule.kind.lower()

        rule_result = global_window.get_register(0)

        try:
            rule_index = self.program.rules.index(rule)
        except ValueError:
            rule_index = -1

        register_types = self._get_rule_type_map(rule_index) if rule_index >= 0 else {}

        if rule_kind == "partialobject":
            base_symbol = rule_result
            if not self.value_system._is_object_expr(base_symbol):
                aggregate_object = self.value_system.create_value('object')
                self.value_system.solver.add(base_symbol == aggregate_object)
                global_window.set_register(0, aggregate_object)
                rule_result = aggregate_object
            else:
                rule_result = base_symbol

        branch_guards: List[z3.BoolRef] = []
        branch_result_typed: List[Optional[z3.ExprRef]] = []

        allowed_branch_starts: Optional[Set[int]] = None
        if rule.definitions:
            branch_indices: Set[int] = set()
            for definition in rule.definitions:
                if definition is None:
                    continue
                if isinstance(definition, (list, tuple)) and definition:
                    try:
                        branch_indices.add(int(definition[0]))
                    except (ValueError, TypeError):
                        continue
                elif isinstance(definition, int):
                    branch_indices.add(definition)
            if branch_indices:
                allowed_branch_starts = branch_indices

        instructions = self.program.instructions
        idx = 0
        total = len(instructions)

        while idx < total:
            instr = instructions[idx]

            if instr.opcode == "RuleInit":
                target_rule_index = instr.args[0] if instr.args else None
                if target_rule_index is not None and target_rule_index != rule_index:
                    idx += 1
                    while idx < total and instructions[idx].opcode != "RuleReturn":
                        idx += 1
                    if idx < total and instructions[idx].opcode == "RuleReturn":
                        idx += 1
                    continue

            # Only consider RuleInit blocks that correspond to this rule
            if instr.opcode == "RuleInit" and instr.args and instr.args[0] == rule_index:
                if allowed_branch_starts is not None and idx not in allowed_branch_starts:
                    idx += 1
                    while idx < total and instructions[idx].opcode != "RuleReturn":
                        idx += 1
                    if idx < total and instructions[idx].opcode == "RuleReturn":
                        idx += 1
                    continue

                branch_idx = len(branch_guards)
                branch_window = RegisterWindow(rule.name, branch_idx + 1, self.value_system, register_types)
                branch_window_key = f"{rule.name}__branch_{branch_idx}"
                self.register_windows[branch_window_key] = branch_window

                branch_guard_symbol = self.value_system._fresh_bool(f"{rule.name}_branch_{branch_idx}")

                self.handler.current_window = branch_window
                self.handler.current_branch_guard = branch_guard_symbol
                self.handler.current_branch_rule = rule.name

                branch_conditions: List[z3.BoolRef] = []
                branch_guard_targets: Set[SpanTarget] = set()

                init_targets = self._span_targets_by_instruction.get(idx, [])
                for target in init_targets:
                    branch_guard_targets.add(target)

                idx += 1
                while idx < total:
                    branch_instr = instructions[idx]
                    targets = self._span_targets_by_instruction.get(idx, [])
                    if branch_instr.opcode == "RuleReturn":
                        for target in targets:
                            branch_guard_targets.add(target)
                        break

                    if branch_instr.opcode == "AssertCondition" and branch_instr.args:
                        condition_reg = branch_instr.args[0]
                        condition_val = branch_window.get_register(condition_reg)
                        condition_bool = self.value_system.get_bool(condition_val)
                        branch_conditions.append(condition_bool)
                        # Ensure the condition register is boolean-typed
                        self.value_system.solver.add(self.value_system.is_bool(condition_val))
                        for target in targets:
                            branch_guard_targets.add(target)
                        idx += 1
                        continue

                    if targets:
                        for target in targets:
                            branch_guard_targets.add(target)

                    constraints = self.handler.handle_instruction(branch_instr)
                    for constraint in constraints:
                        self.value_system.solver.add(constraint)
                    idx += 1

                # Capture the branch result register (r0 for the branch window)
                branch_result = branch_window.get_register(0)

                # Propagate any known key universe from the branch result onto the aggregate rule result
                branch_allowed = self.value_system.get_object_allowed_keys(branch_result)
                if not branch_allowed:
                    branch_allowed = self.value_system.get_object_key_hints(branch_result)

                if branch_allowed:
                    existing_allowed = self.value_system.get_object_allowed_keys(rule_result) or set()
                    merged_allowed = set(existing_allowed)
                    merged_allowed.update(branch_allowed)
                    self.value_system.set_object_allowed_keys(rule_result, merged_allowed)
                    for literal_key in merged_allowed:
                        self.value_system.note_object_key_literal(rule_result, literal_key)

                # Build body guard from collected assert conditions (default true if none)
                body_guard = z3.BoolVal(True)
                for condition in branch_conditions:
                    body_guard = z3.And(body_guard, condition)

                if branch_guards and rule_kind not in ("partialset", "partialobject"):
                    body_guard = z3.And(body_guard, z3.Not(z3.Or(branch_guards)))

                self.value_system.solver.add(branch_guard_symbol == body_guard)

                for target in branch_guard_targets:
                    self._add_span_hit_expr(target, branch_guard_symbol)

                if rule_kind == "partialobject":
                    self._merge_partial_object_fields(rule_result, branch_window, branch_guard_symbol)
                else:
                    # When the branch guard holds, the rule result must equal this branch result
                    lhs_typed = global_window.ensure_typed_register(0)
                    rhs_typed = branch_window.ensure_typed_register(0)
                    if lhs_typed is not None and rhs_typed is not None:
                        self.value_system.solver.add(
                            z3.Implies(branch_guard_symbol, lhs_typed == rhs_typed)
                        )
                    else:
                        self.value_system.solver.add(
                            z3.Implies(
                                branch_guard_symbol,
                                self.value_system.value_equal(rule_result, branch_result)
                            )
                        )

                branch_guards.append(branch_guard_symbol)
                branch_result_typed.append(branch_window.ensure_typed_register(0))

                self.handler.current_window = None
                self.handler.current_branch_guard = None

                # Skip the RuleReturn instruction
                while idx < total and instructions[idx].opcode != "RuleReturn":
                    idx += 1
                if idx < total and instructions[idx].opcode == "RuleReturn":
                    idx += 1

                continue

            # For instructions outside branch definitions (e.g., CallRule / Return)
            self.handler.current_window = global_window
            self.handler.current_branch_guard = None
            self.handler.current_branch_rule = rule.name
            outer_targets = self._span_targets_by_instruction.get(idx, [])
            for target in outer_targets:
                self._add_span_hit_expr(target, z3.BoolVal(True))
            constraints = self.handler.handle_instruction(instr)
            for constraint in constraints:
                self.value_system.solver.add(constraint)
            idx += 1

        typed_candidates = [expr for expr in branch_result_typed if expr is not None]
        if len(typed_candidates) == 1:
            current_value = global_window.get_register(0)
            global_window.set_register(0, current_value, typed=typed_candidates[0])

        if branch_guards:
            any_branch_taken = z3.Or(*branch_guards) if len(branch_guards) > 1 else branch_guards[0]
        else:
            any_branch_taken = z3.BoolVal(False)

        self._rule_branch_activity[rule.name] = any_branch_taken

        if rule_kind in ("partialset", "partialobject"):
            # Partial structures can legitimately have zero contributing branches.
            if branch_guards:
                default_guard = z3.Not(any_branch_taken)
                # Constrain the aggregate result to remain an empty collection when no branch fires.
                if rule_kind == "partialset":
                    self.value_system.solver.add(
                        z3.Implies(
                            default_guard,
                            self.value_system.set_size(rule_result) == z3.IntVal(0)
                        )
                    )
                else:
                    # Partial objects should have no keys when no branch fires.
                    self.value_system.solver.add(
                        z3.Implies(
                            default_guard,
                            z3.And(
                                self.value_system.object_fuel(rule_result) == z3.IntVal(1),
                                self.value_system.keylist_height(self.value_system.object_keys(rule_result)) == z3.IntVal(0)
                            )
                        )
                    )
        elif self._rule_returns_boolean(rule):
            default_guard = z3.Not(any_branch_taken)
            false_value = self.value_system.create_value('bool', payload=False)
            self.value_system.solver.add(
                z3.Implies(default_guard, self.value_system.value_equal(rule_result, false_value))
            )
        else:
            # Default to undefined when no branch fires for other complete rules.
            default_guard = z3.Not(any_branch_taken)
            undefined_value = self.value_system.Value.Undefined
            self.value_system.solver.add(
                z3.Implies(default_guard, self.value_system.value_equal(rule_result, undefined_value))
            )
    
    def prepare_with_schema(self, schema_file: str):
        """Load schema and gather key universe BEFORE Z3 conversion.
        
        This must be called after load_rvm_program but before convert_to_z3.
        It recreates the Z3ValueSystem with pattern-based optimizations.
        """
        try:
            # Load and store schema for later use
            with open(schema_file, 'r') as f:
                schema = json.load(f)
            
            self._input_schema = schema
            
            # Gather the key universe from all sources
            print("\n=== Gathering Key Universe ===")
            key_universe = self._gather_key_universe(schema)
            print(f"Total unique keys collected: {len(key_universe)}")
            if key_universe:
                print(f"Keys: {sorted(key_universe)}")
            
            self._key_universe = key_universe
            
            # Recreate Z3ValueSystem with key universe for pattern optimization
            if key_universe and not hasattr(self, '_value_system_recreated'):
                print(f"🔧 Recreating Z3ValueSystem with {len(key_universe)} known keys for pattern optimization")
                self._recreate_value_system_with_keys(key_universe)
            
            # Re-run type inference now that a schema is available
            self._initialize_type_inference(schema=schema)

            print(f"Schema preparation complete")
            
        except Exception as e:
            print(f"Warning: Could not prepare with schema: {e}")
            raise
    
    def add_schema_constraints(self, schema_file: str):
        """Add JSON schema constraints"""
        using_typed = self.value_system is None
        if not using_typed and (not self.handler or self.handler.input_register is None):
            print("Warning: No input register found, cannot add schema constraints")
            return

        if using_typed and self._typed_input_root is None:
            print("Warning: Typed input root not available; skipping schema constraints")
            return

        try:
            # Load schema if not already loaded by prepare_with_schema
            if not hasattr(self, '_input_schema') or self._input_schema is None:
                with open(schema_file, 'r') as f:
                    schema = json.load(f)
                self._input_schema = schema
            else:
                schema = self._input_schema
            
            if using_typed:
                constraints = self._build_schema_constraints_typed(schema, self._typed_input_root, path="input")
                for constraint in constraints:
                    self.solver.add(constraint)
                self._retry_pending_set_add_expansions()
                self._ensure_typed_collections_finalized()
            else:
                input_value = self._get_input_value_expr()
                if input_value is None:
                    print("Warning: Could not locate symbolic input value for schema constraints")
                    return

                constraints = self._build_schema_constraints(schema, input_value, path="input")
                for constraint in constraints:
                    self.value_system.solver.add(constraint)

            print(f"Added schema constraints from {schema_file}")
            
        except Exception as e:
            print(f"Warning: Could not add schema constraints: {e}")

    def _get_input_value_expr(self) -> Optional[z3.ExprRef]:
        """Locate the symbolic Value expression representing the policy input."""
        if not self.handler or self.handler.input_register is None:
            return None

        if self.handler._input_value is not None:
            return self.handler._input_value

        # Prefer the window associated with the entrypoint rule if available
        if self.program and self.program.rules:
            main_name = self.program.rules[0].name
            window = self.register_windows.get(main_name)
            if window and self.handler.input_register in window.registers:
                return window.registers[self.handler.input_register]

        # Fallback: search all register windows
        for window in self.register_windows.values():
            if self.handler.input_register in window.registers:
                return window.registers[self.handler.input_register]

        return None

    def _build_schema_constraints(self, schema: Dict[str, Any], value_expr: z3.ExprRef,
                                  *, path: str, depth: int = 0) -> List[z3.ExprRef]:
        """Recursively translate JSON schema requirements into Z3 constraints."""
        if depth > self.value_system.MAX_NESTING_DEPTH + 8:
            return []

        constraints: List[z3.ExprRef] = []

        # Allow schema combinations (allOf/oneOf/anyOf) – merge conservatively
        if 'allOf' in schema:
            for sub_schema in schema['allOf']:
                constraints.extend(self._build_schema_constraints(sub_schema, value_expr,
                                                                  path=path, depth=depth + 1))
            return constraints

        if 'oneOf' in schema or 'anyOf' in schema:
            key = 'oneOf' if 'oneOf' in schema else 'anyOf'
            option_constraints = []
            for sub_schema in schema.get(key, []):
                sub = self._build_schema_constraints(sub_schema, value_expr,
                                                     path=path, depth=depth + 1)
                if sub:
                    option_constraints.append(z3.And(*sub))
            if option_constraints:
                constraints.append(z3.Or(*option_constraints))
            return constraints

        schema_type = schema.get('type')
        if isinstance(schema_type, list) and schema_type:
            # If multiple types are allowed, accept the disjunction of each type's constraints
            type_constraints = []
            for t in schema_type:
                sub_schema = dict(schema)
                sub_schema['type'] = t
                sub = self._build_schema_constraints(sub_schema, value_expr,
                                                     path=path, depth=depth + 1)
                if sub:
                    type_constraints.append(z3.And(*sub))
            if type_constraints:
                constraints.append(z3.Or(*type_constraints))
            return constraints

        if schema_type == 'object' or 'properties' in schema:
            constraints.append(self.value_system.is_object(value_expr))

            properties = schema.get('properties', {})
            required_fields = schema.get('required', [])

            if required_fields:
                constraints.append(self.value_system.object_fuel(value_expr) >= z3.IntVal(len(required_fields) + 1))

            if schema.get('additionalProperties') is False:
                object_fuel_expr = self.value_system.object_fuel(value_expr)
                constraints.append(object_fuel_expr <= z3.IntVal(len(properties) + 1))
                if not properties:
                    constraints.append(self.value_system.object_fuel(value_expr) == z3.IntVal(1))

            for prop_name, prop_schema in properties.items():
                self.record_key_literal(prop_name)
                key_literal = z3.StringVal(prop_name)
                has_key = self.value_system.object_has_key(value_expr, key_literal)
                field_expr = self.value_system.object_get(value_expr, key_literal)
                self.value_system.note_object_key_literal(value_expr, prop_name)
                sub_constraints = self._build_schema_constraints(prop_schema, field_expr,
                                                                 path=f"{path}.{prop_name}", depth=depth + 1)

                if prop_name in required_fields:
                    constraints.append(has_key)
                    constraints.extend(sub_constraints)
                else:
                    for sub in sub_constraints:
                        constraints.append(z3.Implies(has_key, sub))

            return constraints

        if schema_type in ('number', 'integer'):
            constraints.append(self.value_system.is_number(value_expr))

            number_expr = self.value_system.get_number(value_expr)
            if schema_type == 'integer':
                int_symbol, int_constraint = self.value_system.number_as_int(value_expr)
                constraints.append(int_constraint)
                number_expr = z3.ToReal(int_symbol)

            minimum = schema.get('minimum')
            if minimum is not None:
                comparator = z3.RealVal(str(minimum))
                if schema.get('exclusiveMinimum'):
                    constraints.append(number_expr > comparator)
                else:
                    constraints.append(number_expr >= comparator)

            maximum = schema.get('maximum')
            if maximum is not None:
                comparator = z3.RealVal(str(maximum))
                if schema.get('exclusiveMaximum'):
                    constraints.append(number_expr < comparator)
                else:
                    constraints.append(number_expr <= comparator)

            multiple_of = schema.get('multipleOf')
            if multiple_of is not None and multiple_of != 0:
                divisor = z3.RealVal(str(multiple_of))
                witness_name = self.value_system._fresh_name(f"schema_mul_{path.replace('.', '_').replace('[', '_').replace(']', '_')}_{depth}")
                witness = z3.Int(witness_name)
                constraints.append(z3.Exists([witness], number_expr == divisor * z3.ToReal(witness)))

            return constraints

        if schema_type == 'string' or schema.get('enum'):
            constraints.append(self.value_system.is_string(value_expr))

            enum_values = schema.get('enum')
            if enum_values:
                enum_constraints = [self.value_system.get_string(value_expr) == z3.StringVal(str(opt))
                                    for opt in enum_values]
                if enum_constraints:
                    constraints.append(z3.Or(*enum_constraints))

            min_length = schema.get('minLength')
            if min_length is not None:
                constraints.append(z3.Length(self.value_system.get_string(value_expr)) >= z3.IntVal(min_length))

            max_length = schema.get('maxLength')
            if max_length is not None:
                constraints.append(z3.Length(self.value_system.get_string(value_expr)) <= z3.IntVal(max_length))

            return constraints

        if schema_type == 'boolean':
            constraints.append(self.value_system.is_bool(value_expr))
            return constraints

        if schema_type == 'null':
            constraints.append(self.value_system.is_null(value_expr))
            return constraints

        if schema_type == 'array':
            constraints.append(self.value_system.is_array(value_expr))
            length_expr = self.value_system.array_length(value_expr)
            min_items = schema.get('minItems')
            if min_items is not None:
                constraints.append(length_expr >= z3.IntVal(min_items))
            max_items = schema.get('maxItems')
            if max_items is not None:
                constraints.append(length_expr <= z3.IntVal(max_items))

            items_schema = schema.get('items')
            if isinstance(items_schema, dict):
                max_len = schema.get('maxItems', self.value_system.MAX_ARRAY_LENGTH)
                for idx in range(max_len):
                    element_expr = self.value_system.array_get(value_expr, z3.IntVal(idx))
                    element_constraints = self._build_schema_constraints(items_schema, element_expr,
                                                                         path=f"{path}[{idx}]", depth=depth + 1)
                    if element_constraints:
                        idx_condition = z3.And(z3.IntVal(idx) >= 0, z3.IntVal(idx) < length_expr)
                        for c in element_constraints:
                            constraints.append(z3.Implies(idx_condition, c))

            return constraints

        # Fallback: if schema had no explicit type but included bounds/enum, try to enforce generically
        if 'enum' in schema:
            enum_literals = schema['enum']
            literal_constraints = []
            for literal in enum_literals:
                literal_value, literal_support = self.value_system.build_literal(literal)
                literal_constraints.extend(literal_support)
                literal_constraints.append(self.value_system.value_equal(value_expr, literal_value))
            if literal_constraints:
                constraints.append(z3.Or(*literal_constraints))

        return constraints
    
    def _ensure_global_constraints(self, *, include_entrypoint: bool = True) -> None:
        """Apply any pending heuristic or global constraints before solving/exporting."""
        if include_entrypoint:
            self._apply_entrypoint_requirement()

        if self.value_system is None:
            return

        self.value_system.enforce_object_fuel_bounds(self.value_system.OBJECT_FUEL_SLACK)
        self._assert_global_key_constraint()

    def solve_and_extract(self, output_file: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Solve Z3 constraints and extract result"""
        typed_mode = self.value_system is None

        if typed_mode:
            self._ensure_typed_collections_finalized()

        self._ensure_global_constraints(include_entrypoint=True)

        if typed_mode:
            solver = self.solver
        else:
            solver = self.value_system.solver

        result = solver.check()

        if result == z3.sat:
            model = solver.model()

            json_result = {
                "status": "satisfiable",
                "entrypoint_result": None,
                "input": None,
                "model_size": len(model.decls()),
                "coverage": {}
            }

            if typed_mode:
                json_result["entrypoint_result"] = self._extract_typed_entrypoint_result(model)
                json_result["input"] = self._extract_typed_input(model)
            else:
                if self.program and self.program.rules:
                    main_rule = self.program.rules[0]
                    window_name = main_rule.name

                    if window_name in self.register_windows:
                        window = self.register_windows[window_name]
                        if 0 in window.registers:
                            result_value = window.registers[0]
                            typed_result = self._evaluate_typed_register(window, 0, model)
                            if typed_result is not None:
                                json_result["entrypoint_result"] = typed_result
                            else:
                                try:
                                    extracted = self.value_system.evaluate_value(model, result_value)
                                    json_result["entrypoint_result"] = extracted
                                except Exception:
                                    json_result["entrypoint_result"] = str(
                                        model.eval(result_value, model_completion=True)
                                    )

                if self.handler and self.handler.input_register is not None:
                    try:
                        schema = getattr(self, '_input_schema', None)
                        input_json = self._extract_input_from_model(model, schema)
                        json_result["input"] = input_json
                    except Exception as e:
                        print(f"Warning: Could not extract input from model: {e}")
                        json_result["input"] = {"error": "Could not extract input values"}

            schema = getattr(self, '_input_schema', None)
            if schema and json_result.get("input") is not None:
                self._normalize_result_with_schema(json_result, schema)

            if self.cover_targets:
                hit_summary: Dict[str, bool] = {}
                for target in self.cover_targets:
                    flag = self._span_hit_flags.get(target)
                    if flag is None:
                        hit_summary[target.key()] = False
                        continue
                    try:
                        evaluated = model.eval(flag, model_completion=True)
                        hit_summary[target.key()] = z3.is_true(evaluated)
                    except z3.Z3Exception:
                        hit_summary[target.key()] = False
                json_result["coverage"] = hit_summary

            if output_file:
                with open(output_file, 'w') as f:
                    json.dump(json_result, f, indent=2)

            return json_result

        elif result == z3.unsat:
            return {"status": "unsatisfiable", "entrypoint_result": None, "input": None, "coverage": {}}
        else:
            return {"status": "unknown", "entrypoint_result": None, "input": None, "coverage": {}}
    
    def _resolve_typed_set_expr(self, expr: Any, model: z3.ModelRef) -> Optional[List[Any]]:
        if expr is None:
            return None

        if isinstance(expr, TypedSetValue):
            return self._extract_typed_set(expr, model)

        if isinstance(expr, z3.ExprRef):
            if expr.decl().kind() == z3.Z3_OP_ITE:
                guard_expr = expr.arg(0)
                then_expr = expr.arg(1)
                else_expr = expr.arg(2)
                try:
                    guard_value = model.eval(guard_expr, model_completion=True)
                except z3.Z3Exception:
                    guard_value = guard_expr
                if z3.is_true(guard_value):
                    return self._resolve_typed_set_expr(then_expr, model)
                return self._resolve_typed_set_expr(else_expr, model)

            if z3.is_const(expr):
                placeholder = self._typed_set_placeholders.get(expr.decl().name())
                if placeholder is not None:
                    return self._extract_typed_set(placeholder, model)

        return None

    def _resolve_typed_array_expr(self, expr: Any, model: z3.ModelRef) -> Optional[List[Any]]:
        if expr is None:
            return None

        if isinstance(expr, TypedArrayValue):
            return self._extract_typed_array(expr, model)

        if isinstance(expr, z3.ExprRef):
            if expr.decl().kind() == z3.Z3_OP_ITE:
                guard_expr = expr.arg(0)
                then_expr = expr.arg(1)
                else_expr = expr.arg(2)
                try:
                    guard_value = model.eval(guard_expr, model_completion=True)
                except z3.Z3Exception:
                    guard_value = guard_expr
                if z3.is_true(guard_value):
                    return self._resolve_typed_array_expr(then_expr, model)
                return self._resolve_typed_array_expr(else_expr, model)

            if z3.is_const(expr):
                placeholder = self._typed_array_placeholders.get(expr.decl().name())
                if placeholder is not None:
                    return self._extract_typed_array(placeholder, model)

        return None

    def _extract_typed_array(self, typed_array: TypedArrayValue, model: z3.ModelRef) -> List[Any]:
        if typed_array.length_symbol is None:
            length_value = len(typed_array.elements)
        else:
            try:
                evaluated_length = model.eval(typed_array.length_symbol, model_completion=True)
            except z3.Z3Exception:
                evaluated_length = typed_array.length_symbol

            if z3.is_int_value(evaluated_length):
                try:
                    length_value = evaluated_length.as_long()
                except z3.Z3Exception:
                    length_value = len(typed_array.elements)
            else:
                length_value = len(typed_array.elements)

        length_value = max(length_value, 0)

        def _extract_element(element: Union[z3.ExprRef, TypedObjectValue, TypedSetValue, TypedArrayValue], declared_type: Optional[RegorusType]) -> Any:
            if isinstance(element, TypedObjectValue):
                return self._extract_typed_object(element, model)

            if isinstance(element, TypedSetValue):
                return self._extract_typed_set(element, model)

            if isinstance(element, TypedArrayValue):
                return self._extract_typed_array(element, model)

            evaluated = element
            if isinstance(element, z3.ExprRef):
                try:
                    evaluated = model.eval(element, model_completion=True)
                except z3.Z3Exception:
                    evaluated = element

            coerced = self._coerce_model_value(evaluated, declared_type)
            if coerced is None:
                if isinstance(evaluated, z3.ExprRef) and z3.is_string_value(evaluated):
                    coerced = evaluated.as_string()
                elif isinstance(evaluated, z3.ExprRef) and z3.is_bool(evaluated):
                    coerced = z3.is_true(evaluated)
                elif isinstance(evaluated, z3.ExprRef) and z3.is_int_value(evaluated):
                    try:
                        coerced = evaluated.as_long()
                    except z3.Z3Exception:
                        coerced = str(evaluated)
                elif isinstance(evaluated, z3.ExprRef) and z3.is_rational_value(evaluated):
                    coerced = self._coerce_numeric_value(evaluated)
                else:
                    coerced = str(evaluated)

            return coerced

        result: List[Any] = []
        for index in range(length_value):
            element = typed_array.elements.get(index)
            if element is None:
                result.append(None)
                continue

            result.append(_extract_element(element, typed_array.element_type))

        if typed_array.dynamic_elements:
            for key in sorted(typed_array.dynamic_elements.keys()):
                element = typed_array.dynamic_elements[key]
                declared_type = typed_array.dynamic_element_types.get(key, typed_array.element_type)
                extracted = _extract_element(element, declared_type)
                result.append(extracted)

        return result

    def _resolve_typed_object_expr(self, expr: Any, model: z3.ModelRef) -> Optional[Dict[str, Any]]:
        if expr is None:
            return None

        if isinstance(expr, TypedObjectValue):
            return self._extract_typed_object(expr, model)

        if isinstance(expr, z3.ExprRef):
            if expr.decl().kind() == z3.Z3_OP_ITE:
                guard_expr = expr.arg(0)
                then_expr = expr.arg(1)
                else_expr = expr.arg(2)
                try:
                    guard_value = model.eval(guard_expr, model_completion=True)
                except z3.Z3Exception:
                    guard_value = guard_expr
                if z3.is_true(guard_value):
                    return self._resolve_typed_object_expr(then_expr, model)
                return self._resolve_typed_object_expr(else_expr, model)

            if z3.is_const(expr):
                placeholder = self._typed_object_placeholders.get(expr.decl().name())
                if placeholder is not None:
                    return self._extract_typed_object(placeholder, model)

        return None

    def _extract_typed_set(self, typed_set: TypedSetValue, model: z3.ModelRef) -> List[Any]:
        result: List[Any] = []
        element_type = typed_set.element_type

        guards = typed_set.element_guards if hasattr(typed_set, "element_guards") else []

        for idx, element in enumerate(typed_set.elements):
            guard_expr: Optional[z3.BoolRef] = None
            if guards and idx < len(guards):
                guard_expr = guards[idx]

            if guard_expr is not None:
                try:
                    guard_value = model.eval(guard_expr, model_completion=True)
                except z3.Z3Exception:
                    guard_value = guard_expr
                if z3.is_false(guard_value):
                    continue

            if isinstance(element, TypedObjectValue):
                result.append(self._extract_typed_object(element, model))
                continue

            if isinstance(element, TypedSetValue):
                result.append(self._extract_typed_set(element, model))
                continue

            if isinstance(element, z3.ExprRef):
                try:
                    evaluated = model.eval(element, model_completion=True)
                except z3.Z3Exception:
                    evaluated = element

                resolved = self._resolve_typed_set_expr(evaluated, model)
                if resolved is not None:
                    result.append(resolved)
                    continue

                coerced = self._coerce_model_value(evaluated, element_type)
                if coerced is None:
                    if z3.is_string_value(evaluated):
                        coerced = evaluated.as_string()
                    elif z3.is_bool(evaluated):
                        coerced = z3.is_true(evaluated)
                    elif z3.is_int_value(evaluated):
                        try:
                            coerced = evaluated.as_long()
                        except z3.Z3Exception:
                            coerced = str(evaluated)
                    elif z3.is_rational_value(evaluated):
                        coerced = self._coerce_numeric_value(evaluated)
                    elif z3.is_const(evaluated):
                        placeholder = self._typed_set_placeholders.get(evaluated.decl().name())
                        if placeholder is not None and placeholder is not typed_set:
                            coerced = self._extract_typed_set(placeholder, model)
                        else:
                            coerced = str(evaluated)
                    else:
                        coerced = str(evaluated)

                result.append(coerced)
                continue

            result.append(element)

        return result

    def _extract_typed_entrypoint_result(self, model: z3.ModelRef) -> Optional[Any]:
        expr = self._typed_entrypoint_expr
        if expr is None:
            entry_rule_index = self._get_entrypoint_rule_index()
            if entry_rule_index is not None:
                expr = self.typed_rule_registers.get(entry_rule_index, {}).get(0)

        if expr is None:
            return None

        object_result = self._resolve_typed_object_expr(expr, model)
        if object_result is not None:
            return object_result

        set_result = self._resolve_typed_set_expr(expr, model)
        if set_result is not None:
            return set_result

        # Handle TypedObjectValue (object results)
        if isinstance(expr, TypedObjectValue):
            return self._extract_typed_object(expr, model)

        if isinstance(expr, TypedSetValue):
            return self._extract_typed_set(expr, model)

        # Handle Z3 expressions
        if not isinstance(expr, z3.ExprRef):
            return str(expr)

        try:
            evaluated = model.eval(expr, model_completion=True)
        except z3.Z3Exception:
            evaluated = expr

        reg_type = self._typed_entrypoint_type
        coerced = self._coerce_model_value(evaluated, reg_type)
        if coerced is not None:
            return coerced

        if z3.is_string_value(evaluated):
            return evaluated.as_string()
        if z3.is_bool(evaluated):
            return z3.is_true(evaluated)
        if z3.is_int_value(evaluated):
            try:
                return evaluated.as_long()
            except z3.Z3Exception:
                pass
        if z3.is_rational_value(evaluated):
            coerced_number = self._coerce_numeric_value(evaluated)
            if coerced_number is not None:
                return coerced_number

        return str(evaluated)

    def _extract_typed_input(self, model: z3.ModelRef) -> Optional[Any]:
        root = self._typed_input_root
        if root is None:
            return None
        return self._extract_typed_object(root, model)

    def _normalize_result_with_schema(self, result_json: Dict[str, Any], schema: Optional[Mapping[str, Any]]) -> None:
        if not isinstance(schema, Mapping):
            return

        input_data = result_json.get("input")
        if input_data is None:
            return

        state = {
            "preferred_indices": defaultdict(int),
            "fallback_counters": defaultdict(int),
        }

        normalized_input = self._coerce_value_for_schema(
            input_data,
            schema,
            pointer="$",
            state=state,
            depth=0,
            index=None,
        )
        result_json["input"] = normalized_input

    def _schema_primary_type(self, schema: Mapping[str, Any]) -> Optional[str]:
        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            for candidate in schema_type:
                if isinstance(candidate, str):
                    return candidate
            return None
        if isinstance(schema_type, str):
            return schema_type
        if "properties" in schema:
            return "object"
        if "items" in schema:
            return "array"
        return None

    def _coerce_value_for_schema(
        self,
        value: Any,
        schema: Optional[Mapping[str, Any]],
        *,
        pointer: str,
        state: Dict[str, defaultdict],
        depth: int,
        index: Optional[int],
    ) -> Any:
        if schema is None or not isinstance(schema, Mapping) or depth > 64:
            return value

        enum_values = schema.get("enum")
        schema_type = self._schema_primary_type(schema)

        if enum_values and value in enum_values:
            return value

        if schema_type == "object":
            source_dict = value if isinstance(value, dict) else {}
            properties = schema.get("properties") or {}
            required = schema.get("required") or []

            normalized: Dict[str, Any] = {}

            for key, prop_schema in properties.items():
                child_pointer = self._format_schema_pointer(pointer, key=key)
                has_key = key in source_dict
                raw_child = source_dict.get(key)

                normalized_child = None
                if has_key:
                    normalized_child = self._coerce_value_for_schema(
                        raw_child,
                        prop_schema,
                        pointer=child_pointer,
                        state=state,
                        depth=depth + 1,
                        index=None,
                    )

                if normalized_child is None and key in required:
                    normalized_child = self._synthesize_value_for_schema(
                        prop_schema,
                        pointer=child_pointer,
                        state=state,
                        depth=depth + 1,
                        index=0,
                    )

                if normalized_child is not None:
                    normalized[key] = normalized_child
                elif has_key and key not in required:
                    normalized[key] = raw_child

            for key in required:
                if key not in normalized:
                    prop_schema = properties.get(key, {})
                    child_pointer = self._format_schema_pointer(pointer, key=key)
                    normalized[key] = self._synthesize_value_for_schema(
                        prop_schema,
                        pointer=child_pointer,
                        state=state,
                        depth=depth + 1,
                        index=0,
                    )

            for key, raw_value in source_dict.items():
                if key in normalized or key in properties:
                    continue
                normalized[key] = raw_value

            return normalized

        if schema_type == "array":
            items_schema = schema.get("items")
            if isinstance(items_schema, list):
                items_schema = items_schema[0] if items_schema else None

            source_list = value if isinstance(value, list) else []
            normalized_items: List[Any] = []

            if items_schema is None:
                normalized_items.extend(source_list)
            else:
                for idx, item in enumerate(source_list):
                    child_pointer = self._format_schema_pointer(pointer, idx=idx)
                    normalized_item = self._coerce_value_for_schema(
                        item,
                        items_schema,
                        pointer=child_pointer,
                        state=state,
                        depth=depth + 1,
                        index=idx,
                    )
                    if normalized_item is None:
                        normalized_item = self._synthesize_value_for_schema(
                            items_schema,
                            pointer=child_pointer,
                            state=state,
                            depth=depth + 1,
                            index=idx,
                        )
                    normalized_items.append(normalized_item)

                min_items_raw = schema.get("minItems")
                try:
                    min_items = int(min_items_raw)
                except (TypeError, ValueError):
                    min_items = 0

                while len(normalized_items) < min_items:
                    idx = len(normalized_items)
                    child_pointer = self._format_schema_pointer(pointer, idx=idx)
                    normalized_items.append(
                        self._synthesize_value_for_schema(
                            items_schema,
                            pointer=child_pointer,
                            state=state,
                            depth=depth + 1,
                            index=idx,
                        )
                    )

            return normalized_items

        if schema_type == "boolean":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in ("true", "1", "yes"):
                    return True
                if lowered in ("false", "0", "no"):
                    return False
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return bool(value)
            return self._synthesize_value_for_schema(
                schema,
                pointer=pointer,
                state=state,
                depth=depth + 1,
                index=index,
            )

        if schema_type in ("integer", "number"):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value) if schema_type == "integer" else float(value)
            if isinstance(value, str):
                try:
                    parsed = int(value) if schema_type == "integer" else float(value)
                    return parsed
                except ValueError:
                    pass
            return self._synthesize_value_for_schema(
                schema,
                pointer=pointer,
                state=state,
                depth=depth + 1,
                index=index,
            )

        if schema_type == "string":
            if isinstance(value, str) and value.strip():
                return value
            return self._synthesize_value_for_schema(
                schema,
                pointer=pointer,
                state=state,
                depth=depth + 1,
                index=index,
            )

        if enum_values:
            return enum_values[0]

        if "default" in schema:
            return schema.get("default")

        return value

    def _synthesize_value_for_schema(
        self,
        schema: Optional[Mapping[str, Any]],
        *,
        pointer: str,
        state: Dict[str, defaultdict],
        depth: int,
        index: Optional[int],
    ) -> Any:
        if schema is None or not isinstance(schema, Mapping) or depth > 64:
            return None

        schema_type = self._schema_primary_type(schema)

        if schema_type == "object":
            properties = schema.get("properties") or {}
            required = schema.get("required") or []
            synthesized: Dict[str, Any] = {}
            for key in required:
                child_pointer = self._format_schema_pointer(pointer, key=key)
                child_schema = properties.get(key, {})
                synthesized[key] = self._synthesize_value_for_schema(
                    child_schema,
                    pointer=child_pointer,
                    state=state,
                    depth=depth + 1,
                    index=0,
                )
            return synthesized

        if schema_type == "array":
            items_schema = schema.get("items")
            if isinstance(items_schema, list):
                items_schema = items_schema[0] if items_schema else None

            min_items_raw = schema.get("minItems")
            try:
                min_items = int(min_items_raw)
            except (TypeError, ValueError):
                min_items = 0

            length = max(min_items, 1) if min_items else 0

            synthesized_items: List[Any] = []
            for idx in range(length):
                child_pointer = self._format_schema_pointer(pointer, idx=idx)
                synthesized_items.append(
                    self._synthesize_value_for_schema(
                        items_schema,
                        pointer=child_pointer,
                        state=state,
                        depth=depth + 1,
                        index=idx,
                    )
                )
            return synthesized_items

        if schema_type == "boolean":
            default = schema.get("default")
            if isinstance(default, bool):
                return default
            return False

        if schema_type in ("integer", "number"):
            default = schema.get("default")
            if isinstance(default, (int, float)) and not isinstance(default, bool):
                return int(default) if schema_type == "integer" else float(default)
            meta = schema.get("x-z3")
            if isinstance(meta, Mapping):
                preferred = meta.get("preferredValues")
                if isinstance(preferred, Sequence) and preferred:
                    first = preferred[0]
                    try:
                        return int(first) if schema_type == "integer" else float(first)
                    except (TypeError, ValueError):
                        pass
            return 0 if schema_type == "integer" else 0.0

        if schema_type == "string" or schema_type is None:
            return self._select_schema_string(schema, pointer, state, index=index)

        enum_values = schema.get("enum")
        if enum_values:
            return enum_values[0]

        if "default" in schema:
            return schema.get("default")

        return ""

    def _select_schema_string(
        self,
        schema: Optional[Mapping[str, Any]],
        pointer: str,
        state: Dict[str, defaultdict],
        *,
        index: Optional[int],
    ) -> str:
        meta = schema.get("x-z3") if isinstance(schema, Mapping) else None
        preferred: Sequence[Any] = ()
        fallback_pattern: Optional[str] = None

        if isinstance(meta, Mapping):
            preferred_candidate = meta.get("preferredValues")
            if isinstance(preferred_candidate, Sequence):
                preferred = preferred_candidate
            fallback_value = meta.get("fallback")
            if isinstance(fallback_value, str):
                fallback_pattern = fallback_value

        if preferred:
            pref_index = state["preferred_indices"][pointer]
            if pref_index < len(preferred):
                candidate = preferred[pref_index]
                state["preferred_indices"][pointer] += 1
                if isinstance(candidate, str) and candidate:
                    return candidate

        if isinstance(schema, Mapping):
            default = schema.get("default")
            if isinstance(default, str) and default:
                return default
            enum_values = schema.get("enum")
            if isinstance(enum_values, Sequence) and enum_values:
                first_enum = enum_values[0]
                if isinstance(first_enum, str) and first_enum:
                    return first_enum

        counter = state["fallback_counters"][pointer]
        state["fallback_counters"][pointer] += 1
        format_index = index if index is not None else counter

        if fallback_pattern:
            try:
                return fallback_pattern.format(index=format_index, counter=counter)
            except Exception:
                return fallback_pattern

        base = pointer.rsplit('.', 1)[-1] if '.' in pointer else pointer
        base = base.split('[', 1)[0]
        if not base or base == "$":
            base = "value"
        return f"{base}-{format_index}"

    def _format_schema_pointer(self, pointer: str, key: Optional[str] = None, idx: Optional[int] = None) -> str:
        if key is not None:
            if pointer and pointer != "$":
                return f"{pointer}.{key}"
            return f"$.{key}" if pointer == "$" else key
        if idx is not None:
            return f"{pointer}[{idx}]"
        return pointer

    def _extract_typed_object(self, typed_obj: TypedObjectValue, model: z3.ModelRef) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in typed_obj.fields.items():
            if isinstance(value, TypedObjectValue):
                result[key] = self._extract_typed_object(value, model)
                continue

            if isinstance(value, TypedSetValue):
                result[key] = self._extract_typed_set(value, model)
                continue

            if isinstance(value, TypedArrayValue):
                result[key] = self._extract_typed_array(value, model)
                continue

            field_type = typed_obj.field_types.get(key)

            resolved_object = self._resolve_typed_object_expr(value, model)
            if resolved_object is not None:
                result[key] = resolved_object
                continue

            resolved_array = self._resolve_typed_array_expr(value, model)
            if resolved_array is not None:
                result[key] = resolved_array
                continue

            resolved_set = self._resolve_typed_set_expr(value, model)
            if resolved_set is not None:
                result[key] = resolved_set
                continue

            evaluated = value
            if isinstance(value, z3.ExprRef):
                try:
                    evaluated = model.eval(value, model_completion=True)
                except z3.Z3Exception:
                    evaluated = value

                resolved_object = self._resolve_typed_object_expr(evaluated, model)
                if resolved_object is not None:
                    result[key] = resolved_object
                    continue

                resolved_array = self._resolve_typed_array_expr(evaluated, model)
                if resolved_array is not None:
                    result[key] = resolved_array
                    continue

                resolved_set = self._resolve_typed_set_expr(evaluated, model)
                if resolved_set is not None:
                    result[key] = resolved_set
                    continue

            if isinstance(field_type, ArrayType):
                result[key] = [] if resolved_array is None else resolved_array
                continue

            resolved_object = self._resolve_typed_object_expr(evaluated, model)
            if resolved_object is not None:
                result[key] = resolved_object
                continue

            resolved_array = self._resolve_typed_array_expr(evaluated, model)
            if resolved_array is not None:
                result[key] = resolved_array
                continue

            resolved_set = self._resolve_typed_set_expr(evaluated, model)
            if resolved_set is not None:
                result[key] = resolved_set
                continue

            coerced = self._coerce_model_value(evaluated, field_type)
            if coerced is None:
                resolved_set_type = self._resolve_set_type(field_type) if field_type is not None else None
                placeholder_set = None
                if isinstance(value, z3.ExprRef) and z3.is_const(value):
                    placeholder_set = self._typed_set_placeholders.get(value.decl().name())
                if placeholder_set is not None:
                    coerced = self._extract_typed_set(placeholder_set, model)
                elif resolved_set_type is not None:
                    coerced = []
                elif isinstance(value, z3.ExprRef) and value.sort().kind() == z3.Z3_UNINTERPRETED_SORT:
                    sort_name = value.sort().name()
                    if isinstance(sort_name, str) and sort_name.lower().startswith("typedsetresult"):
                        coerced = []

                if coerced is None:
                    if z3.is_string_value(evaluated):
                        coerced = evaluated.as_string()
                    elif z3.is_bool(evaluated):
                        coerced = z3.is_true(evaluated)
                    elif z3.is_int_value(evaluated):
                        try:
                            coerced = evaluated.as_long()
                        except z3.Z3Exception:
                            coerced = str(evaluated)
                    elif z3.is_rational_value(evaluated):
                        coerced = self._coerce_numeric_value(evaluated)
                    else:
                        coerced = str(evaluated)

            result[key] = coerced

        return result

    def _extract_input_from_model(self, model: z3.ModelRef, schema: Optional[Dict] = None) -> Dict[str, Any]:
        """Extract input JSON from Z3 model using pure Z3 analysis"""
        if not self.handler or self.handler.input_register is None:
            return None
            
        input_value = self._get_input_value_expr()
        if input_value is None:
            return {"error": "Input register not found"}
        
        # Use pure Z3 model analysis - no fallbacks
        try:
            return self._extract_from_z3_model_advanced(model, input_value, schema)
        except Exception as e:
            return {"error": f"Z3 model extraction failed: {e}"}
    
    def _extract_from_z3_model_advanced(self, model: z3.ModelRef, input_value: z3.ExprRef, schema: Optional[Dict] = None) -> Dict[str, Any]:
        """Extract input from Z3 model by evaluating actual Z3 variables"""
        if not schema:
            try:
                extracted = self.value_system.evaluate_value(model, input_value)
                if extracted is None:
                    return {}
                return extracted
            except Exception:
                return {}

        result = {}
            
        # Use Z3's model evaluation to get actual assigned values
        print(f"Analyzing Z3 model with {len(model.decls())} declarations")
        
        # Try to evaluate the input_value directly using Z3's model
        try:
            # Evaluate the input register to see what Z3 actually assigned
            input_eval = model.eval(input_value, model_completion=True)
            print(f"Z3 evaluated input_value as: {input_eval}")
            
            # If we can extract the structure directly from Z3's evaluation, use that
            if hasattr(self, 'handler') and self.handler:
                # Use the generic Z3 JSON extractor instead of manual parsing
                from z3_json_extractor import Z3JsonExtractor
                extractor = Z3JsonExtractor(self.value_system)
                extracted = extractor.extract_json_from_model(model, input_value, schema)
                if extracted and extracted.success:
                    return extracted.data if extracted.data is not None else {}
                elif extracted:
                    print("Warning: JSON extraction reported issues:")
                    for msg in extracted.errors:
                        print(f"  Error: {msg}")
                    for msg in extracted.warnings:
                        print(f"  Warning: {msg}")
        except Exception as e:
            print(f"Direct Z3 evaluation failed: {e}")
        
        # Fallback: return empty result if Z3 evaluation doesn't work
        return result
    
    def export_smt2(self, output_file: str):
        """Export Z3 constraints as SMT2 file using Z3's native SMT2 generation"""
        typed_mode = self.value_system is None
        if not typed_mode:
            self._ensure_global_constraints(include_entrypoint=True)
            solver = self.value_system.solver
        else:
            solver = self.solver

        with open(output_file, 'w') as f:
            # Use Z3's built-in SMT2 export functionality
            # This creates a clean SMT2 file with proper syntax
            smt2_content = solver.to_smt2()
            f.write(smt2_content)
            
            # Add commands to get the model
            f.write("(check-sat)\n")
            f.write("(get-model)\n")
    


# ==============================================================================
# Main Entry Point
# ==============================================================================

def main():
    """Main entry point for RVM to Z3 converter"""
    import os

    parser = argparse.ArgumentParser(
        description="Convert an RVM program into Z3 constraints and optionally solve it."
    )
    parser.add_argument("rvm_file", help="Path to the RVM program JSON file")
    parser.add_argument(
        "legacy_schema",
        nargs="?",
        help="(deprecated) Schema JSON path supplied positionally",
    )
    parser.add_argument(
        "legacy_output",
        nargs="?",
        help="(deprecated) Output prefix supplied positionally",
    )
    parser.add_argument(
        "--schema",
        dest="schema_flag",
        help="Schema JSON file for constraint generation",
    )
    parser.add_argument(
        "--no-schema",
        action="store_true",
        help="Skip adding schema constraints entirely",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_prefix_flag",
        help="Output prefix (without directory). Defaults to 'output'",
    )
    parser.add_argument(
        "--cover",
        dest="cover_spans",
        action="append",
        default=[],
        help="Require the model to satisfy the given source span. Format: 'path:line' or 'path:line,line,...' for multiple lines. Example: 'policy.rego:10,15,20'. Repeat flag to track spans from different files.",
    )
    parser.add_argument(
        "--no-solve",
        action="store_true",
        help="Skip solving and only export the generated SMT2 constraints.",
    )
    parser.set_defaults(entrypoint_requirement="any")
    requirement_group = parser.add_mutually_exclusive_group()
    requirement_group.add_argument(
        "--require-success",
        dest="entrypoint_requirement",
        action="store_const",
        const="success",
    help="Require the entrypoint rule to succeed.",
    )
    requirement_group.add_argument(
        "--require-failure",
        dest="entrypoint_requirement",
        action="store_const",
        const="failure",
        help="Require the entrypoint rule to fail (produce an undefined result or false value).",
    )
    requirement_group.add_argument(
        "--no-entrypoint-constraint",
        dest="entrypoint_requirement",
        action="store_const",
        const="any",
        help="Do not constrain the entrypoint outcome (default).",
    )

    args = parser.parse_args()

    if args.schema_flag and args.no_schema:
        parser.error("Cannot use --schema and --no-schema together")

    # Resolve schema path with backward compatibility for positional args
    schema_file = args.schema_flag
    output_prefix = args.output_prefix_flag

    if args.no_schema:
        schema_file = None
        if output_prefix is None:
            if args.legacy_output is not None:
                output_prefix = args.legacy_output
            elif args.legacy_schema is not None:
                output_prefix = args.legacy_schema
    else:
        if schema_file is None:
            schema_file = args.legacy_schema
        if output_prefix is None:
            output_prefix = args.legacy_output

    if output_prefix is None:
        output_prefix = "output"

    # Ensure tmp directory exists and use it for all output
    os.makedirs("tmp", exist_ok=True)
    output_prefix = f"tmp/{output_prefix}"

    print(f"🔧 Real RVM to Z3 Converter")
    print(f"   RVM file: {args.rvm_file}")
    if schema_file:
        print(f"   Schema file: {schema_file}")
    elif args.no_schema or schema_file is None:
        print("   Schema file: <none> (schema constraints disabled)")
    print(f"   Output prefix: {output_prefix}")
    mode = (getattr(args, "entrypoint_requirement", "any") or "any").lower()
    if mode == "success":
        print("   Entrypoint requirement: success")
    elif mode == "failure":
        print("   Entrypoint requirement: failure")
    else:
        print("   Entrypoint requirement: unconstrained")
    print()
    
    try:
        # Load and convert RVM program
        converter = RealRVMToZ3Converter()
        converter.entrypoint_requirement = getattr(args, "entrypoint_requirement", "any")

        print("📁 Loading RVM program...")
        program = converter.load_rvm_program(args.rvm_file)
        print(f"   Loaded {len(program.rules)} rules")
        print(f"   Entrypoint: {program.entrypoint}")

        if args.cover_spans:
            print("🎯 Tracking coverage targets:")
            converter.set_cover_targets(args.cover_spans)
            for span_text in args.cover_spans:
                print(f"   - {span_text}")
        else:
            converter.set_cover_targets([])
        
        # Phase 1: Prepare with schema (gather keys, recreate value system)
        # This MUST happen before convert_to_z3
        if schema_file:
            print("📋 Preparing with schema...")
            converter.prepare_with_schema(schema_file)
        
        # Phase 2: Convert to Z3 (creates handler and symbolic values)
        print("🔄 Converting to Z3 constraints...")
        solver = converter.convert_to_z3()
        print(f"   Generated {len(solver.assertions())} constraints")
        
        # Phase 3: Add schema constraints to the converted program
        if schema_file:
            print("📋 Adding schema constraints...")
            converter.add_schema_constraints(schema_file)
        
        result = None
        if args.no_solve:
            print("⚡ Solver execution skipped (--no-solve)")
        else:
            print("⚡ Solving constraints...")
            result = converter.solve_and_extract(f"{output_prefix}_result.json")
            
            if result:
                print(f"   Result: {result['status']}")
                if result['status'] == 'sat':
                    print(f"   Model size: {result['model_size']} declarations")
                    print(f"   Output saved to: {output_prefix}_result.json")
        
        # Export SMT2
        smt_file = f"{output_prefix}.smt2"
        converter.export_smt2(smt_file)
        print(f"   SMT2 exported to: {smt_file}")
        
        print("✅ Conversion complete")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()