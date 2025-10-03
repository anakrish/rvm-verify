# Test 9: Comprehensions (array, set, object)
# Tests all three types of comprehensions
# RVM constructs: COMPREHENSION_BEGIN, COMPREHENSION_YIELD, COMPREHENSION_END

package test09_comprehensions

import rego.v1

# Array comprehension - collect all admin users
admin_users := [user |
    some user in input.users
    user.role == "admin"
]

# Set comprehension - collect unique departments
departments := {dept |
    some user in input.users
    dept := user.department
}

# Object comprehension - map user IDs to names
user_names := {id: name |
    some user in input.users
    id := user.id
    name := user.name
}

# Rule using comprehensions
allow if {
    count(admin_users) > 0
    "engineering" in departments
    user_names[input.requester_id]
}