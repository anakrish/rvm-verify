# Test 3: Basic arithmetic and comparison
# Uses arithmetic operations and comparisons
# RVM constructs: LOAD_INPUT, OBJECT_GET, LOAD_LITERAL, GREATER_THAN, AND

package test03_arithmetic

import rego.v1

# Rule that combines multiple arithmetic and relational checks across nested input fields
allow if {
    total_experience := input.user.profile.age + input.user.profile.experience_years
    total_experience >= 35
    total_experience <= 60

    adjusted_balance := input.accounts.primary.balance - input.accounts.primary.pending_fees
    adjusted_balance > 1000
    adjusted_balance < 50000

    weighted_score := input.user.scores.math * 1.5 + input.user.scores.science * 0.75
    weighted_score >= 120

    avg_projects := (input.metrics.projects_completed + input.metrics.projects_reviewed) / input.metrics.years_tracked
    avg_projects >= 4

    input.flags.status == "active"
    input.system.checks.region == "us-east"
    input.system.checks.last_login_hours < 48
}