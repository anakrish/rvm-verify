# Test 10: Complex nested policy with loops
# Tests nested loops, complex conditions, and every/some constructs
# RVM constructs: Nested loops, EVERY/FOREACH semantics, complex control flow

package test10_complex_nested

import rego.v1

# Helper function to check resource permissions
valid_resource_access(user, resource) if {
    # Every required permission must be present
    required_perms := resource.required_permissions
    every perm in required_perms {
        perm in user.permissions
    }
}

# Check if user can access any resource in category
can_access_category(user, category) if {
    some resource_id
    resource := input.resources[resource_id]
    resource.category == category
    valid_resource_access(user, resource)
}

# Main authorization rule with complex nested logic
allow if {
    # User must be active
    input.user.status == "active"
    
    # User must have valid session
    input.session.expires_at > time.now_ns()
    
    # Check category-based access
    can_access_category(input.user, input.requested_category)
    
    # Additional constraints based on time and context
    some valid_time_window in input.user.allowed_hours
    current_hour := time.parse_rfc3339_ns(time.now_ns()).hour
    current_hour >= valid_time_window.start
    current_hour <= valid_time_window.end
}

# Violation detection using complex nested conditions
violations contains violation if {
    some user_id
    user := input.users[user_id]
    
    # Check for users with excessive permissions
    count(user.permissions) > input.max_permissions_per_user
    
    violation := {
        "type": "excessive_permissions",
        "user_id": user_id,
        "permission_count": count(user.permissions)
    }
}

violations contains violation if {
    some resource_id
    resource := input.resources[resource_id]
    
    # Check for resources with no valid owners
    owners := [owner |
        some user_id
        user := input.users[user_id]
        resource_id in user.owned_resources
        owner := user_id
    ]
    
    count(owners) == 0
    
    violation := {
        "type": "orphaned_resource", 
        "resource_id": resource_id
    }
}