# Test 2: Input field access
# Accesses a field from the input object
# RVM constructs: LOAD_INPUT, OBJECT_GET, ASSIGN

package test02_input_access

import rego.v1

# Rule that accesses input.name field
allow if input.name == "admin"