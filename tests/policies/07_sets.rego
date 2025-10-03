# Test 7: Set operations and partial sets
# Tests set operations and partial set rules
# RVM constructs: SET_CONTAINS, partial set rules

package test07_sets

import rego.v1

# Partial set rule - collects all matching resources
allowed_resources contains resource if {
    some resource
    input.resources[resource].public == true
}

allowed_resources contains resource if {
    some resource  
    input.resources[resource].owner == input.user.id
}

# Rule that uses set operations
allow if {
    "read" in input.user.permissions
    input.resource in allowed_resources
}