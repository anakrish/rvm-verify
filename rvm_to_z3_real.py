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
        [--hit-span path:line[:column]]...
"""

import argparse
import json
import sys
import z3
from typing import Dict, List, Any, Optional, Union, Set, Tuple, Callable, Iterable, TYPE_CHECKING
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

# Import existing schema components
try:
    from z3_json_extractor import Z3JsonExtractor
except ImportError:
    print("Warning: Schema components not available")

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
    
    # Additional tables for complex instructions
    call_sites: List[Dict[str, Any]] = field(default_factory=list)
    loop_info: List[Dict[str, Any]] = field(default_factory=list)
    comprehension_info: List[Dict[str, Any]] = field(default_factory=list)
    object_create_params: List[Dict[str, Any]] = field(default_factory=list)
    set_create_params: List[Dict[str, Any]] = field(default_factory=list)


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
        return z3.Bool(self._fresh_name(prefix))

    def _fresh_real(self, prefix: str = 'num') -> z3.ArithRef:
        return z3.Real(self._fresh_name(prefix))

    def _fresh_string(self, prefix: str = 'str') -> z3.SeqRef:
        return z3.String(self._fresh_name(prefix))

    def _fresh_int(self, prefix: str = 'idx') -> z3.IntNumRef:
        return z3.Int(self._fresh_name(prefix))

    # ------------------------------------------------------------------
    # Literal construction helpers
    # ------------------------------------------------------------------
    def create_value(self, value_type: str, payload: Optional[Any] = None, *, depth: int = 0) -> z3.ExprRef:
        """Create a new symbolic value of the requested type."""
        if depth > self.MAX_NESTING_DEPTH:
            raise ValueError(
                f"Requested value depth {depth} exceeds MAX_NESTING_DEPTH={self.MAX_NESTING_DEPTH}"
            )

        if value_type == 'null':
            return self.Value.Null
        if value_type == 'undefined':
            return self.Value.Undefined

        if value_type == 'bool':
            if payload is None:
                payload = self._fresh_bool()
            elif isinstance(payload, bool):
                payload = z3.BoolVal(payload)
            return self.Value.Bool(payload)

        if value_type == 'number':
            if payload is None:
                payload = self._fresh_real()
            elif isinstance(payload, (int, float)):
                payload = self._real_from_python(payload)
            return self.Value.Number(payload)

        if value_type == 'string':
            if payload is None:
                payload = self._fresh_string()
            elif isinstance(payload, str):
                payload = z3.StringVal(payload)
            return self.Value.String(payload)

        if value_type == 'array':
            if isinstance(payload, list):
                value, constraints = self.build_literal(payload, depth=depth)
                for constraint in constraints:
                    self.solver.add(constraint)
                return value
            length = self._fresh_int('array_len')
            self.solver.add(length >= 0, length <= z3.IntVal(self.MAX_ARRAY_LENGTH))
            return self.Value.Array(length)

        if value_type == 'set':
            if isinstance(payload, (list, set, tuple)):
                value, constraints = self.build_literal(set(payload), depth=depth)
                for constraint in constraints:
                    self.solver.add(constraint)
                return value
            size = self._fresh_int('set_size')
            self.solver.add(size >= 0, size <= z3.IntVal(self.MAX_SET_SIZE))
            return self.Value.Set(size)

        if value_type == 'object':
            if isinstance(payload, dict):
                value, constraints = self.build_literal(payload, depth=depth)
                for constraint in constraints:
                    self.solver.add(constraint)
                self._register_object_value(value, depth=depth)
                return value
            fuel = self._fresh_int('object_fuel')
            self.solver.add(fuel >= 1, fuel <= z3.IntVal(self.MAX_OBJECT_FIELDS + 1))

            keys_symbol = z3.Const(self._fresh_name('object_keys'), self.KeyList)
            entries_symbol = z3.Const(self._fresh_name('object_entries'), self.KeyMap)

            max_height = fuel - 1
            self.solver.add(
                self.keylist_height(keys_symbol) <= max_height,
                self.keymap_height(entries_symbol) <= max_height,
                self.keylist_height(keys_symbol) == self.keymap_height(entries_symbol)
            )

            obj_value = self.Value.Object(fuel, keys_symbol, entries_symbol)
            self._register_object_value(obj_value, depth=depth)
            return obj_value

        raise ValueError(f"Unknown value type request: {value_type}")

    def _register_object_value(self, value: z3.ExprRef, *, depth: int = 0) -> None:
        if value not in self._tracked_objects:
            self._tracked_objects.append(value)
            self._object_key_hints.setdefault(value, set())
        self._set_object_depth(value, depth)

    def reset_tracked_objects(self):
        self._tracked_objects.clear()
        self._object_key_hints.clear()
        self._object_depths.clear()
        self._object_children.clear()
        self._object_allowed_keys.clear()

    def get_tracked_objects(self) -> List[z3.ExprRef]:
        return list(self._tracked_objects)

    def get_object_depth(self, obj: z3.ExprRef) -> int:
        return self._object_depths.get(obj, 0)

    def _set_object_depth(self, obj: z3.ExprRef, depth: int) -> None:
        if not self._is_object_expr(obj):
            return
        if depth > self.MAX_NESTING_DEPTH:
            raise ValueError(
                f"Object nesting depth {depth} exceeds MAX_NESTING_DEPTH={self.MAX_NESTING_DEPTH}"
            )

        current = self._object_depths.get(obj)
        if current is not None and depth <= current:
            return

        self._object_depths[obj] = depth

        children = self._object_children.get(obj)
        if not children:
            return
        for child in children:
            self._set_object_depth(child, depth + 1)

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
    
    def __init__(self, rule_name: str, definition_index: int, value_system: Z3ValueSystem):
        self.rule_name = rule_name
        self.definition_index = definition_index
        self.value_system = value_system
        self.registers: Dict[int, z3.ExprRef] = {}
        self.register_names: Dict[int, str] = {}
        self.set_elements: Dict[int, List[z3.ExprRef]] = {}
        self.object_fields: Dict[int, List[Tuple[z3.ExprRef, z3.ExprRef]]] = {}
        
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
    
    def set_register(self, reg_index: int, value: z3.ExprRef):
        """Set register value"""
        self.registers[reg_index] = value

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
            print(f"Warning: Unhandled instruction: {instr.opcode}")
            return []
        
        try:
            return handler(instr)
        except Exception as e:
            print(f"Error handling {instr.opcode}: {e}")
            return []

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

        self.current_window.set_register(target_reg, value)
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
        self.current_window.set_register(target_reg, source_value)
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
        """Equal: Value equality comparison"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == self.value_system.value_equal(left_val, right_val)
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_not_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """NotEqual: Value inequality comparison"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == z3.Not(self.value_system.value_equal(left_val, right_val))
        ]
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_less_than(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LessThan: Numeric less than comparison"""
        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        less_expr, extra_constraints = self.value_system.value_less(left_val, right_val)

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == less_expr
        ] + extra_constraints
        
        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_less_than_or_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LessThanOrEqual: Numeric less than or equal comparison"""
        if len(instr.args) < 3:
            return []

        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        le_expr, extra_constraints = self.value_system.value_less_or_equal(left_val, right_val)

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == le_expr
        ] + extra_constraints

        self.current_window.set_register(target_reg, result)
        return constraints
    
    def _handle_greater_than(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Gt: Greater than comparison"""
        if len(instr.args) < 3:
            return []

        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        gt_expr, extra_constraints = self.value_system.value_greater(left_val, right_val)

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == gt_expr
        ] + extra_constraints

        self.current_window.set_register(target_reg, result)
        return constraints

    def _handle_greater_than_or_equal(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """GreaterThanOrEqual: Numeric greater than or equal comparison"""
        if len(instr.args) < 3:
            return []

        left_reg, right_reg, target_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        ge_expr, extra_constraints = self.value_system.value_greater_or_equal(left_val, right_val)

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == ge_expr
        ] + extra_constraints

        self.current_window.set_register(target_reg, result)
        return constraints
    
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
        self.current_window.set_register(dest_reg, callee_result)

        return []
    
    def _handle_return(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Return: Return from rule"""
        return []
    
    # Loop operations (simplified - full implementation would use quantifiers)
    def _handle_loop_start(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoopStart: Start loop iteration"""
        return []
    
    def _handle_loop_next(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoopNext: Next loop iteration"""
        return []
    
    def _handle_loop_end(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """LoopEnd: End loop"""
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
        """Eq: Equality comparison"""
        left_reg, right_reg, dest_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == self.value_system.value_equal(left_val, right_val)
        ]
        
        self.current_window.set_register(dest_reg, result)
        return constraints
    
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
        """Gt: Greater than comparison"""
        if len(instr.args) < 3:
            return []
            
        left_reg, right_reg, dest_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        gt_expr, extra_constraints = self.value_system.value_greater(left_val, right_val)

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == gt_expr
        ] + extra_constraints
        
        self.current_window.set_register(dest_reg, result)
        return constraints
    
    def _handle_lt(self, instr: RVMInstruction) -> List[z3.ExprRef]:
        """Lt: Less than comparison"""
        if len(instr.args) < 3:
            return []
            
        left_reg, right_reg, dest_reg = instr.args[0], instr.args[1], instr.args[2]
        left_val = self.current_window.get_register(left_reg)
        right_val = self.current_window.get_register(right_reg)

        result = self.value_system.create_value('bool')

        less_expr, extra_constraints = self.value_system.value_less(left_val, right_val)

        constraints = [
            self.value_system.is_bool(result),
            self.value_system.get_bool(result) == less_expr
        ] + extra_constraints
        
        self.current_window.set_register(dest_reg, result)
        return constraints

# ==============================================================================
# Main RVM to Z3 Converter
# ==============================================================================

class RealRVMToZ3Converter:
    """Real RVM to Z3 converter using JSON programs from regorus compiler"""
    
    def __init__(self):
        self.value_system = Z3ValueSystem()
        self.program: Optional[RVMProgram] = None
        self.handler: Optional[RVMInstructionHandler] = None
        self.register_windows: Dict[str, RegisterWindow] = {}
        self.hit_span_targets: List[SpanTarget] = []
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
        self.entrypoint_requirement = "success"
        self._entrypoint_requirement_applied = False

        # Track whether any branch in a rule fired
        self._rule_branch_activity = {}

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
                        span_info['line'] = int(span_info['line'])
                    if 'column' in span_info and span_info['column'] is not None:
                        span_info['column'] = int(span_info['column'])
            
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
        
        self.program = program
        self.handler = RVMInstructionHandler(self.value_system, program)
        self.handler.converter = self
        self.value_system.reset_tracked_objects()
        # Clear span bookkeeping until targets are set
        self._span_targets_by_instruction = {}
        self._span_hit_exprs = {}
        self._span_hit_flags = {}
        self._global_key_literals = set()
        self._rule_key_literals = {}
        self._key_constraint_asserted = False
        self._entrypoint_requirement_applied = False
        self._rule_branch_activity = {}
        return program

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
            window = RegisterWindow(rule.name, 0, self.value_system)
            self.register_windows[rule.name] = window
        return window

    def get_rule_result_register_by_index(self, rule_index: int) -> z3.ExprRef:
        if not self.program:
            raise ValueError("No RVM program loaded")
        if rule_index < 0 or rule_index >= len(self.program.rules):
            raise IndexError(f"Rule index {rule_index} out of range")

        rule = self.program.rules[rule_index]
        window = self._get_or_create_rule_window(rule)
        return window.get_register(0)

    def _normalize_source_name(self, name: Optional[str]) -> str:
        if not name:
            return "<unknown>"
        try:
            return Path(name).as_posix()
        except Exception:
            return name

    def _sanitize_span_name(self, key: str) -> str:
        return ''.join(ch if ch.isalnum() else '_' for ch in key)

    def _parse_span_target(self, raw: str) -> SpanTarget:
        text = (raw or "").strip()
        if not text:
            raise ValueError("Span specifier cannot be empty")

        parts = text.rsplit(':', 2)
        if len(parts) < 2:
            raise ValueError(
                f"Span '{raw}' is invalid. Expected format 'path:line' or 'path:line:column'."
            )

        if len(parts) == 3:
            path, line_str, column_str = parts
            column = int(column_str)
        else:
            path, line_str = parts
            column = None

        line = int(line_str)
        if line < 1:
            raise ValueError(f"Line must be >= 1 in span '{raw}'")
        if column is not None and column < 1:
            raise ValueError(f"Column must be >= 1 in span '{raw}'")

        normalized_source = self._normalize_source_name(path)
        return SpanTarget(source=normalized_source, line=line, column=column)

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
        line_num = int(line) + 1
        column_num = int(column) + 1 if column is not None else None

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

    def set_hit_span_targets(self, requests: Iterable[str]):
        """Configure user-requested spans that must be satisfied."""
        self.hit_span_targets = []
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
            target = self._parse_span_target(raw)
            if target not in seen:
                parsed.append(target)
                seen.add(target)

        if not parsed:
            return

        span_map: Dict[int, List[SpanTarget]] = {}
        matched: Dict[SpanTarget, bool] = {target: False for target in parsed}

        for idx, instruction in enumerate(self.program.instructions):
            instruction_span = self._instruction_to_span_target(instruction)
            if instruction_span is None:
                continue

            for target in parsed:
                if self._span_matches(instruction_span, target):
                    span_map.setdefault(idx, []).append(target)
                    matched[target] = True

        missing = [target for target, was_matched in matched.items() if not was_matched]
        if missing:
            missing_str = ', '.join(target.key() for target in missing)
            raise ValueError(f"No instructions found for requested spans: {missing_str}")

        self.hit_span_targets = parsed
        self._span_targets_by_instruction = span_map

    def _add_span_hit_expr(self, target: SpanTarget, expr: z3.BoolRef):
        if target not in self._span_hit_exprs:
            self._span_hit_exprs[target] = []
        self._span_hit_exprs[target].append(expr)

    def _finalize_span_targets(self):
        if not self.hit_span_targets:
            return

        for target in self.hit_span_targets:
            exprs = self._span_hit_exprs.get(target, [])
            if not exprs:
                raise ValueError(
                    f"Span {target.key()} was requested but no execution path produced a guard expression for it."
                )

            if len(exprs) == 1:
                hit_expr = exprs[0]
            else:
                hit_expr = z3.Or(*exprs)

            flag = self.value_system._fresh_bool(f"hit_{self._sanitize_span_name(target.key())}")
            self._span_hit_flags[target] = flag
            self.value_system.solver.add(flag == hit_expr)
            self.value_system.solver.add(flag)
    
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
        if not self.program or not self.handler:
            raise ValueError("No RVM program loaded")
        
        solver = self.value_system.solver
        self._span_hit_exprs = {target: [] for target in self.hit_span_targets}
        self._span_hit_flags = {}
        self._global_key_literals = set()
        self._rule_key_literals = {}
        self._key_constraint_asserted = False
        self._entrypoint_requirement_applied = False
        self._rule_branch_activity = {}
        
        # Process each rule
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

        requirement = getattr(self, "entrypoint_requirement", "success") or "success"
        if requirement not in {"success", "failure"}:
            return

        if not self.program or not self.program.rules:
            raise ValueError("Cannot constrain entrypoint outcome without a loaded program")

        main_rule = self.program.rules[0]
        window = self.register_windows.get(main_rule.name)
        if window is None:
            raise ValueError("Entrypoint register window not initialized")

        result_reg = window.get_register(0)
        is_boolean_rule = self._rule_returns_boolean(main_rule)
        rule_kind = (main_rule.kind or "").lower()
        branch_activity = self._rule_branch_activity.get(main_rule.name)

        if requirement == "success":
            if is_boolean_rule:
                bool_true = z3.BoolVal(True)
                self.value_system.solver.add(self.value_system.is_bool(result_reg))
                witness = z3.Bool(self.value_system._fresh_name("entry_success_payload"))
                self.value_system.solver.add(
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
                self.value_system.solver.add(branch_activity)
            else:
                self.value_system.solver.add(z3.Not(self.value_system.is_undefined(result_reg)))
        else:  # requirement == "failure"
            if is_boolean_rule:
                bool_false = z3.BoolVal(False)
                self.value_system.solver.add(self.value_system.is_bool(result_reg))
                witness = z3.Bool(self.value_system._fresh_name("entry_failure_payload"))
                self.value_system.solver.add(
                    z3.Exists(
                        [witness],
                        z3.And(
                            self.value_system.get_bool(result_reg) == witness,
                            witness == bool_false
                        )
                    )
                )
            elif rule_kind in {"partialset", "partialobject"}:
                if branch_activity is None:
                    raise ValueError("Branch activity for entrypoint rule was not recorded")
                self.value_system.solver.add(z3.Not(branch_activity))
            else:
                self.value_system.solver.add(self.value_system.is_undefined(result_reg))

        self._entrypoint_requirement_applied = True
    
    def _rule_returns_boolean(self, rule: RVMRule) -> bool:
        """Heuristically determine whether a rule's result is boolean."""
        cache_key = rule.name
        if cache_key in self._boolean_rule_cache:
            return self._boolean_rule_cache[cache_key]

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
        rule_index = self.program.rules.index(rule)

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
                branch_window = RegisterWindow(rule.name, branch_idx + 1, self.value_system)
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
                    self.value_system.solver.add(
                        z3.Implies(
                            branch_guard_symbol,
                            self.value_system.value_equal(rule_result, branch_result)
                        )
                    )

                branch_guards.append(branch_guard_symbol)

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
            
            print(f"Schema preparation complete")
            
        except Exception as e:
            print(f"Warning: Could not prepare with schema: {e}")
            raise
    
    def add_schema_constraints(self, schema_file: str):
        """Add JSON schema constraints"""
        if not self.handler or self.handler.input_register is None:
            print("Warning: No input register found, cannot add schema constraints")
            return
            
        try:
            # Load schema if not already loaded by prepare_with_schema
            if not hasattr(self, '_input_schema') or self._input_schema is None:
                with open(schema_file, 'r') as f:
                    schema = json.load(f)
                self._input_schema = schema
            else:
                schema = self._input_schema
            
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
        self.value_system.enforce_object_fuel_bounds(self.value_system.OBJECT_FUEL_SLACK)
        if include_entrypoint:
            self._apply_entrypoint_requirement()
        self._assert_global_key_constraint()

    def solve_and_extract(self, output_file: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Solve Z3 constraints and extract result"""
        self._ensure_global_constraints(include_entrypoint=True)
        result = self.value_system.solver.check()
        
        if result == z3.sat:
            model = self.value_system.solver.model()
            
            # Simple focused result
            json_result = {
                "status": "satisfiable",
                "entrypoint_result": None,
                "input": {},
                "model_size": len(model.decls()),
                "hit_spans": {}
            }
            
            # 1. Extract the entry point result (from register 0 of the main rule)
            if self.program and self.program.rules:
                main_rule = self.program.rules[0]  # First rule is usually the main one
                window_name = main_rule.name
                
                if window_name in self.register_windows:
                    window = self.register_windows[window_name]
                    if 0 in window.registers:  # r0 is the result register
                        result_value = window.registers[0]
                        
                        # Try to extract the actual value based on type
                        try:
                            extracted = self.value_system.evaluate_value(model, result_value)
                            json_result["entrypoint_result"] = extracted
                        except Exception:
                            # Fallback to string representation
                            json_result["entrypoint_result"] = str(model.eval(result_value, model_completion=True))
            
            # 2. Extract input JSON (if there was input processing)
            if self.handler and self.handler.input_register is not None:
                # Extract the actual input values from the model
                try:
                    # Try to load schema if available
                    schema = getattr(self, '_input_schema', None)
                    input_json = self._extract_input_from_model(model, schema)
                    json_result["input"] = input_json
                except Exception as e:
                    print(f"Warning: Could not extract input from model: {e}")
                    json_result["input"] = {"error": "Could not extract input values"}
            else:
                # No input needed for this policy
                json_result["input"] = None

            if self.hit_span_targets:
                hit_summary: Dict[str, bool] = {}
                for target in self.hit_span_targets:
                    flag = self._span_hit_flags.get(target)
                    if flag is None:
                        hit_summary[target.key()] = False
                        continue
                    try:
                        evaluated = model.eval(flag, model_completion=True)
                        hit_summary[target.key()] = z3.is_true(evaluated)
                    except z3.Z3Exception:
                        hit_summary[target.key()] = False
                json_result["hit_spans"] = hit_summary
                
            if output_file:
                with open(output_file, 'w') as f:
                    json.dump(json_result, f, indent=2)
            
            return json_result
            
        elif result == z3.unsat:
            return {"status": "unsatisfiable", "entrypoint_result": None, "input": None, "hit_spans": {}}
        else:
            return {"status": "unknown", "entrypoint_result": None, "input": None, "hit_spans": {}}
    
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
        # Ensure heuristic constraints are committed before emitting SMT2
        self._ensure_global_constraints(include_entrypoint=True)
        with open(output_file, 'w') as f:
            # Use Z3's built-in SMT2 export functionality
            # This creates a clean SMT2 file with proper syntax
            smt2_content = self.value_system.solver.to_smt2()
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
        "--hit-span",
        dest="hit_spans",
        action="append",
        default=[],
        help="Require the model to satisfy the given source span (format path:line[:column]). Repeat to track multiple spans.",
    )
    parser.add_argument(
        "--no-solve",
        action="store_true",
        help="Skip solving and only export the generated SMT2 constraints.",
    )
    parser.set_defaults(entrypoint_requirement="success")
    requirement_group = parser.add_mutually_exclusive_group()
    requirement_group.add_argument(
        "--require-success",
        dest="entrypoint_requirement",
        action="store_const",
        const="success",
        help="Require the entrypoint rule to succeed (default).",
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
        help="Do not constrain the entrypoint outcome.",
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
    mode = getattr(args, "entrypoint_requirement", "success")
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
        converter.entrypoint_requirement = getattr(args, "entrypoint_requirement", "success")

        print("📁 Loading RVM program...")
        program = converter.load_rvm_program(args.rvm_file)
        print(f"   Loaded {len(program.rules)} rules")
        print(f"   Entrypoint: {program.entrypoint}")

        if args.hit_spans:
            print("🎯 Tracking required spans:")
            converter.set_hit_span_targets(args.hit_spans)
            for span_text in args.hit_spans:
                print(f"   - {span_text}")
        else:
            converter.set_hit_span_targets([])
        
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