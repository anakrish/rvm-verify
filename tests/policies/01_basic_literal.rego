# Test 1: Basic literal assignment
# This policy just returns a constant string value
# RVM constructs: LOAD_LITERAL, ASSIGN

package test01_basic_literal

import rego.v1

# Simple rule that returns a constant
allow := "permitted"