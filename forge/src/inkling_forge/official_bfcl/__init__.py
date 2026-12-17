"""Vendored Berkeley Function Calling Leaderboard (BFCL) AST checker modules.

Source: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
License: Apache-2.0 (original headers/license apply).

Copied: eval_checker/ast_eval/ast_checker.py, type converters, and the two small
constants modules it imports. The upstream `MODEL_CONFIG_MAPPING[model].underscore_to_dot`
lookup was removed because the Inkling model configs set `underscore_to_dot=False`
and the full model_config module pulls in heavy optional dependencies.
"""
