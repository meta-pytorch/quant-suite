# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Recorded quantization outputs for ``mx_plus_golden_vectors.py``. DATA ONLY.

The ``mx_plus`` suite: the same format, inputs and seeding protocol as
``recipe/tests/golden_vectors_data.py``, over ``MX_PLUS_PRESETS``. See
``golden_vectors.py`` there for the column definitions, the reproduction inputs
and the regeneration command.

Regenerating is an explicit act, never a reflex. A red golden check means the
quantization output moved; that is the signal this harness exists to produce.
"""

# GPU the table was recorded on. Reported on failure: a mismatch on a different
# architecture is a different question from a mismatch on this one.
GENERATED_ON: str = "NVIDIA B200"

GOLDEN_VECTOR_TABLE: str = """
mxfp4_plus2_l_had16|qdq_triton_mega|bfloat16 32x384 bfloat16 85ae40b01d9be9418d8cd8b5a7a91482023ac390a8c5098f6feebae518a8e837 -3.75 4.5 0.00494385 0 0
mxfp4_plus2_l_had16|qdq_triton_mega|float32 32x384 float32 bd7e1d06135e229292477ce2aeaa0d3b7b145c9183d60de392867fd113bc2899 -3.75 4.5 0.00470988 0 0
mxfp4_plus2_l_had16|qdq|bfloat16 32x384 bfloat16 85ae40b01d9be9418d8cd8b5a7a91482023ac390a8c5098f6feebae518a8e837 -3.75 4.5 0.00494385 0 0
mxfp4_plus2_l_had16|qdq|float32 32x384 float32 bd7e1d06135e229292477ce2aeaa0d3b7b145c9183d60de392867fd113bc2899 -3.75 4.5 0.00470988 0 0
mxfp4_plus2_r_had16|qdq_triton_mega|bfloat16 32x384 bfloat16 b5e17dfc203d184397244da427cd5da752e1e4debe46e186532119152cef58dd -3.75 4.5 0.0100911 0 0
mxfp4_plus2_r_had16|qdq_triton_mega|float32 32x384 float32 5f863ce27ca4d0919e72a2295efcc9247a988a5c72f1fcd254e5cbb1a03a797d -3.75 4.5 0.0098877 0 0
mxfp4_plus2_r_had16|qdq|bfloat16 32x384 bfloat16 b5e17dfc203d184397244da427cd5da752e1e4debe46e186532119152cef58dd -3.75 4.5 0.0100911 0 0
mxfp4_plus2_r_had16|qdq|float32 32x384 float32 5f863ce27ca4d0919e72a2295efcc9247a988a5c72f1fcd254e5cbb1a03a797d -3.75 4.5 0.0098877 0 0
mxfp4_plus2|qdq_triton_mega|bfloat16 32x384 bfloat16 33b17bfeaf18b3d78aca71667d36c7c8d8e6b2ab0807de8d951d2fb9d22c915d -5 4 -0.0146993 0 0
mxfp4_plus2|qdq_triton_mega|float32 32x384 float32 63a154eb1a363d9dc86989058028107ce033d64bf2cbdbb5dfa26fc254bf2233 -5 4 -0.0146891 0 0
mxfp4_plus2|qdq|bfloat16 32x384 bfloat16 33b17bfeaf18b3d78aca71667d36c7c8d8e6b2ab0807de8d951d2fb9d22c915d -5 4 -0.0146993 0 0
mxfp4_plus2|qdq|float32 32x384 float32 63a154eb1a363d9dc86989058028107ce033d64bf2cbdbb5dfa26fc254bf2233 -5 4 -0.0146891 0 0
"""
