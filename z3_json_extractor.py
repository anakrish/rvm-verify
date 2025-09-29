#!/usr/bin/env python3
"""
Z3 JSON Value Extractor

A library for extracting JSON values from Z3 models using schema information.
This provides generic extraction without hardcoded field names.

Usage:
    extractor = Z3JsonExtractor(value_system)
    json_data = extractor.extract_json_from_model(model, root_value, schema)
"""

import z3
from typing import Dict, List, Any, Optional, Union, Set
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    """Result of JSON extraction from Z3 model"""
    success: bool
    data: Any
    errors: List[str]
    warnings: List[str]


class Z3JsonExtractor:
    """Extract JSON values from Z3 models using schema guidance"""
    
    def __init__(self, value_system):
        """Initialize with Z3 value system"""
        self.value_system = value_system
        self.extraction_cache = {}  # Cache for repeated value extractions
    
    def _evaluate_cached(self, model: z3.ModelRef, value: z3.ExprRef) -> Any:
        """Evaluate a Value expression to Python data with caching."""
        cache_key = str(value)
        if cache_key not in self.extraction_cache:
            evaluated = self.value_system.evaluate_value(model, value)
            self.extraction_cache[cache_key] = evaluated
        return self.extraction_cache[cache_key]
        
    def extract_json_from_model(self, model: z3.ModelRef, root_value: z3.ExprRef, 
                               schema: Optional[Dict] = None) -> ExtractionResult:
        """
        Extract JSON data from Z3 model using schema guidance
        
        Args:
            model: Z3 model containing satisfying assignments
            root_value: Root value expression to extract from
            schema: Optional JSON schema to guide extraction
            
        Returns:
            ExtractionResult with extracted data and any errors/warnings
        """
        errors = []
        warnings = []
        
        try:
            # Clear cache for new extraction
            self.extraction_cache.clear()
            
            # Extract based on schema if provided, otherwise infer type
            if schema:
                data = self._extract_with_schema(model, root_value, schema, errors, warnings)
            else:
                data = self._extract_by_type_inference(model, root_value, errors, warnings)
                
            return ExtractionResult(
                success=len(errors) == 0,
                data=data,
                errors=errors,
                warnings=warnings
            )
            
        except Exception as e:
            errors.append(f"Extraction failed: {str(e)}")
            return ExtractionResult(
                success=False,
                data=None,
                errors=errors,
                warnings=warnings
            )
    
    def _extract_with_schema(self, model: z3.ModelRef, value: z3.ExprRef, 
                           schema: Dict, errors: List[str], warnings: List[str]) -> Any:
        """Extract value using JSON schema guidance"""
        
        schema_type = schema.get('type')
        
        if schema_type == 'object':
            return self._extract_object_with_schema(model, value, schema, errors, warnings)
        elif schema_type == 'array':
            return self._extract_array_with_schema(model, value, schema, errors, warnings)
        elif schema_type == 'string':
            return self._extract_string_value(model, value, errors, warnings)
        elif schema_type == 'number' or schema_type == 'integer':
            return self._extract_number_value(model, value, errors, warnings)
        elif schema_type == 'boolean':
            return self._extract_boolean_value(model, value, errors, warnings)
        elif schema_type == 'null':
            return None
        else:
            # Handle anyOf, oneOf, etc.
            if 'anyOf' in schema:
                return self._extract_with_any_of(model, value, schema['anyOf'], errors, warnings)
            else:
                warnings.append(f"Unknown schema type: {schema_type}")
                return self._extract_by_type_inference(model, value, errors, warnings)
    
    def _extract_object_with_schema(self, model: z3.ModelRef, obj_value: z3.ExprRef,
                                  schema: Dict, errors: List[str], warnings: List[str]) -> Dict[str, Any]:
        """Extract object using schema properties"""
        
        # Verify it's actually an object
        if not self._is_type(model, obj_value, 'object'):
            evaluated = model.eval(obj_value, model_completion=True) if obj_value is not None else 'None'
            errors.append(f"Expected object type in model, got value: {evaluated}")
            # Try to extract anyway using fallback method
            return self._extract_object_by_inference(model, obj_value, errors, warnings)
            
        result = {}
        properties = schema.get('properties', {})
        required = schema.get('required', [])
        
        # Extract each property defined in schema
        for prop_name, prop_schema in properties.items():
            try:
                field_value = self._get_object_field(model, obj_value, prop_name)
                
                if field_value is not None:
                    # Recursively extract the field value
                    extracted = self._extract_with_schema(model, field_value, prop_schema, errors, warnings)
                    if extracted is not None:
                        result[prop_name] = extracted
                elif prop_name in required:
                    # Required field missing - try to generate satisfying value
                    warnings.append(f"Required field '{prop_name}' not found in model, generating default")
                    result[prop_name] = self._generate_default_value(prop_schema)
            except Exception as e:
                if prop_name in required:
                    errors.append(f"Failed to extract required field '{prop_name}': {str(e)}")
                else:
                    warnings.append(f"Failed to extract optional field '{prop_name}': {str(e)}")
        
        # Handle additionalProperties if specified
        if schema.get('additionalProperties', True):
            # Try to find additional fields not in schema
            additional_fields = self._find_additional_object_fields(model, obj_value, set(properties.keys()))
            for field_name, field_value in additional_fields.items():
                if field_name not in result:
                    extracted = self._extract_by_type_inference(model, field_value, errors, warnings)
                    if extracted is not None:
                        result[field_name] = extracted
        
        return result
    
    def _extract_array_with_schema(self, model: z3.ModelRef, array_value: z3.ExprRef,
                                 schema: Dict, errors: List[str], warnings: List[str]) -> List[Any]:
        """Extract array using schema items definition"""
        
        if not self._is_type(model, array_value, 'array'):
            errors.append("Expected array type in model")
            return []
            
        result = []
        items_schema = schema.get('items', {})
        
        try:
            # Get array length
            length = self._get_array_length(model, array_value)
            
            # Extract each element
            for i in range(length):
                try:
                    element_value = self._get_array_element(model, array_value, i)
                    if element_value is not None:
                        extracted = self._extract_with_schema(model, element_value, items_schema, errors, warnings)
                        if extracted is not None:
                            result.append(extracted)
                except Exception as e:
                    warnings.append(f"Failed to extract array element {i}: {str(e)}")
                    
        except Exception as e:
            errors.append(f"Failed to extract array: {str(e)}")
            
        return result
    
    def _extract_by_type_inference(self, model: z3.ModelRef, value: z3.ExprRef,
                                 errors: List[str], warnings: List[str]) -> Any:
        """Extract value by inferring type from Z3 model"""
        
        # Check cache first
        value_str = str(value)
        if value_str in self.extraction_cache:
            return self.extraction_cache[value_str]
        
        try:
            evaluated = self._evaluate_cached(model, value)
            result = evaluated
            if isinstance(evaluated, list):
                pass
            elif isinstance(evaluated, dict):
                pass
            elif isinstance(evaluated, (bool, type(None), int, float, str)):
                pass
            else:
                warnings.append(f"Could not determine type for value: {value}")
                result = evaluated
            
            # Cache result
            self.extraction_cache[value_str] = result
            return result
            
        except Exception as e:
            errors.append(f"Type inference failed for {value}: {str(e)}")
            return None
    
    def _extract_boolean_value(self, model: z3.ModelRef, value: z3.ExprRef,
                             errors: List[str], warnings: List[str]) -> Optional[bool]:
        """Extract boolean value from model"""
        try:
            bool_expr = self.value_system.get_bool(value)
            bool_val = model.eval(bool_expr, model_completion=True)
            return z3.is_true(bool_val)
        except Exception as e:
            errors.append(f"Failed to extract boolean: {str(e)}")
            return None
    
    def _extract_number_value(self, model: z3.ModelRef, value: z3.ExprRef,
                            errors: List[str], warnings: List[str]) -> Optional[Union[int, float]]:
        """Extract number value from model"""
        try:
            num_expr = self.value_system.get_number(value)
            num_val = model.eval(num_expr, model_completion=True)
            if z3.is_int_value(num_val):
                return int(num_val.as_long())
            return self.value_system._real_to_python(num_val)
        except Exception as e:
            errors.append(f"Failed to extract number: {str(e)}")
            return None
    
    def _extract_string_value(self, model: z3.ModelRef, value: z3.ExprRef,
                            errors: List[str], warnings: List[str]) -> Optional[str]:
        """Extract string value from model"""
        try:
            str_expr = self.value_system.get_string(value)
            str_val = model.eval(str_expr, model_completion=True)
            return self.value_system._string_to_python(str_val)
        except Exception as e:
            errors.append(f"Failed to extract string: {str(e)}")
            return None
    
    def _extract_object_by_inference(self, model: z3.ModelRef, obj_value: z3.ExprRef,
                                   errors: List[str], warnings: List[str]) -> Dict[str, Any]:
        """Extract object by finding field assignments in model"""
        try:
            value = self._evaluate_cached(model, obj_value)
            if isinstance(value, dict):
                return value
        except Exception as e:
            warnings.append(f"Object inference extraction failed: {str(e)}")
        return {}
    
    def _extract_array_by_inference(self, model: z3.ModelRef, array_value: z3.ExprRef,
                                  errors: List[str], warnings: List[str]) -> List[Any]:
        """Extract array by inferring length and elements"""
        try:
            value = self._evaluate_cached(model, array_value)
            if isinstance(value, list):
                return value
        except Exception as e:
            warnings.append(f"Array inference extraction failed: {str(e)}")
        return []
    
    # Helper methods for Z3 value system interaction
    
    def _is_type(self, model: z3.ModelRef, value: z3.ExprRef, type_name: str) -> bool:
        """Check if value has specified type in model"""
        predicate = {
            'null': self.value_system.is_null,
            'boolean': self.value_system.is_bool,
            'number': self.value_system.is_number,
            'string': self.value_system.is_string,
            'object': self.value_system.is_object,
            'array': self.value_system.is_array,
            'set': self.value_system.is_set,
            'undefined': self.value_system.is_undefined
        }.get(type_name)

        if predicate is None:
            return False

        try:
            return z3.is_true(model.eval(predicate(value), model_completion=True))
        except Exception:
            return False
    
    def _get_object_field(self, model: z3.ModelRef, obj_value: z3.ExprRef, field_name: str) -> Optional[z3.ExprRef]:
        """Get object field value from model"""
        try:
            field_key = z3.StringVal(field_name)
            
            # Check if field exists
            has_key = model.eval(self.value_system.object_has_key(obj_value, field_key), model_completion=True)
            if z3.is_true(has_key):
                return self.value_system.object_get(obj_value, field_key)
            return None
        except Exception as e:
            return None
    
    def _get_array_element(self, model: z3.ModelRef, array_value: z3.ExprRef, index: int) -> Optional[z3.ExprRef]:
        """Get array element from model"""
        try:
            return self.value_system.array_get(array_value, z3.IntVal(index))
        except:
            return None
    
    def _get_array_length(self, model: z3.ModelRef, array_value: z3.ExprRef) -> int:
        """Get array length from model"""
        try:
            length = model.eval(self.value_system.array_length(array_value), model_completion=True)
            if z3.is_int_value(length):
                return int(length.as_long())
            return int(str(length))
        except Exception:
            return 0
    
    def _find_additional_object_fields(self, model: z3.ModelRef, obj_value: z3.ExprRef, 
                                     known_fields: Set[str]) -> Dict[str, z3.ExprRef]:
        """Find additional object fields not in schema"""
        try:
            evaluated = self.value_system.evaluate_value(model, obj_value)
            if isinstance(evaluated, dict):
                result: Dict[str, z3.ExprRef] = {}
                for field in evaluated.keys():
                    if field in known_fields:
                        continue
                    field_key = z3.StringVal(field)
                    result[field] = self.value_system.object_get(obj_value, field_key)
                return result
        except Exception:
            pass
        return {}
    
    def _extract_with_any_of(self, model: z3.ModelRef, value: z3.ExprRef, schemas: List[Dict],
                           errors: List[str], warnings: List[str]) -> Any:
        """Extract value trying each schema in anyOf list"""
        for schema in schemas:
            try:
                return self._extract_with_schema(model, value, schema, [], [])
            except:
                continue
        
        # If none work, fall back to type inference
        warnings.append("No anyOf schema matched, using type inference")
        return self._extract_by_type_inference(model, value, errors, warnings)
    
    def _generate_default_value(self, schema: Dict) -> Any:
        """Generate a reasonable default value for a schema"""
        schema_type = schema.get('type', 'string')
        
        defaults = {
            'string': "example",
            'number': 0,
            'integer': 0,
            'boolean': False,
            'array': [],
            'object': {},
            'null': None
        }
        
        # Check for explicit default
        if 'default' in schema:
            return schema['default']
        
        # Check for examples
        if 'examples' in schema and schema['examples']:
            return schema['examples'][0]
        
        # Use type default  
        return defaults.get(schema_type, None)


# Convenience functions for common use cases

def extract_input_json(value_system, model: z3.ModelRef, input_value: z3.ExprRef, 
                      schema: Optional[Dict] = None) -> Dict[str, Any]:
    """Extract input JSON from Z3 model with optional schema"""
    extractor = Z3JsonExtractor(value_system)
    result = extractor.extract_json_from_model(model, input_value, schema)
    
    if result.success:
        return result.data if result.data is not None else {}
    else:
        return {"errors": result.errors, "warnings": result.warnings}


def extract_any_json(value_system, model: z3.ModelRef, value: z3.ExprRef) -> Any:
    """Extract any JSON value from Z3 model without schema"""
    extractor = Z3JsonExtractor(value_system)
    result = extractor.extract_json_from_model(model, value, None)
    
    return result.data if result.success else None