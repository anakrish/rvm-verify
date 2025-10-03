# Test 8: Object construction and partial objects
# Tests object construction and partial object rules
# RVM constructs: Partial object rules, object construction

package test08_objects

import rego.v1

# Partial object rule - builds response object
response[key] := value if {
    input.include_user_info == true
    key := "user"
    value := input.user.name
}

response[key] := value if {
    input.include_timestamp == true
    key := "timestamp" 
    value := time.now_ns()
}

response[key] := value if {
    key := "status"
    value := "success"
}

# Rule that checks object properties
allow if {
    response.status == "success"
}