# Test 5: Array operations and iteration
# Tests array access and simple iteration
# RVM constructs: ARRAY_GET, ARRAY_LENGTH, LOOP_START, LOOP_NEXT

package test05_array_operations

import rego.v1

# Rule that checks if any permission in array matches
allow if {
    some i
    input.permissions[i] == "read"
}
