# Test 6: Function rules with parameters
# Tests function definitions and parameter passing
# RVM constructs: Function rules, parameter registers, CALL_RULE

package test06_functions

import rego.v1

# Helper function that checks if role is privileged
is_privileged(role) if {
    role == "admin"
}

is_privileged(role) if {
    role == "supervisor"
}

# Main rule using the function
allow if {
    is_privileged(input.user.role)
}

# Function with multiple parameters  
has_permission(user, resource, action) if {
    user.permissions[resource][action] == true
}

# Rule using multi-parameter function
can_access if {
    has_permission(input.user, input.resource, input.action)
}