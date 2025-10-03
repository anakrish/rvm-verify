# Test 4: Multiple rule definitions (else clause)
# Uses multiple rule bodies (else semantics)
# RVM constructs: Multiple rule definitions, JUMP_IF_FALSE

package test04_multiple_definitions

import rego.v1

# Rule with multiple definitions (else semantics)
allow := "admin" if {
    input.user.role == "administrator"
    user_is_trusted
}

allow := "user" if {
    input.user.role == "regular_user"
    user_is_trusted
}

allow := "guest" if {
    input.user.role == "guest"
    user_is_trusted
}

allow := "quarantined" if {
    input.user.role == "regular_user"
    not user_is_trusted
}

# Partial set rule now yields rich role objects
allowed_roles contains {
    "role": "administrator",
    "scopes": global_scopes #{scope | scope := global_scopes[_]}
} if {
    input.user.role == "administrator"
    global_scopes := input.user.global_scopes
}

allowed_roles contains {
    "role": "regular_user",
    "scopes": team_scopes #{scope | scope := team_scopes[_]}
} if {
    input.user.role == "regular_user"
    team_scopes := input.user.team_scopes
}

allowed_roles contains {
    "role": "guest",
    "scopes": {"readonly"}
} if {
    input.user.role == "guest"
}

allowed_roles contains {
    "role": group,
    "scopes": {"member"}
} if {
    group := input.user.groups[_]
}

# Object rule with multiple definitions (no loops)
user_labels["access"] := "full" if {
    input.user.role == "administrator"
}

user_labels["audited"] := true if {
    input.user.verified == true
}

user_labels["access"] := "limited" if {
    input.user.role == "regular_user"
}

user_labels["access"] := "guest" if {
    input.user.role == "guest"
}

# user_labels["flags"] := {flag | flag := feature_flags[_]} if {
#     feature_flags := input.user.feature_flags
#     count(feature_flags) > 0
# }

# user_labels["projects"] := [proj.name | proj := projects[_]] if {
#     projects := input.user.projects
#     count(projects) > 0
# }

result := {
    "decision": allow,
    "roles": allowed_roles,
    "labels": user_labels
}

user_is_trusted if {
    input.user.verified == true
}

user_is_trusted if {
    input.user.role == "administrator"
}