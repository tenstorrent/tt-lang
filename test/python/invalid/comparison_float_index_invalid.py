# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# REQUIRES: ttnn
# RUN: not env TTLANG_COMPILE_ONLY=1 %python %s float-index 2>&1 | FileCheck %s --check-prefix=FLOAT-INDEX
# RUN: not env TTLANG_COMPILE_ONLY=1 %python %s index-float 2>&1 | FileCheck %s --check-prefix=INDEX-FLOAT
# RUN: not env TTLANG_COMPILE_ONLY=1 %python %s float-integer 2>&1 | FileCheck %s --check-prefix=FLOAT-INTEGER

"""Comparing a `ttl.raw_element_read` value with an index is a located error."""

import os
import sys

os.environ["TTLANG_COMPILE_ONLY"] = "1"

import torch
import ttl
import ttnn

MODE = sys.argv[1]


@ttl.operation(grid=(1, 1))
def float_index_comparison(inp):
    dfb = ttl.make_dataflow_buffer_like(inp, shape=(1, 1), block_count=2)

    @ttl.compute()
    def compute():
        pass

    @ttl.datamovement()
    def reader():
        with dfb.reserve() as block:
            ttl.copy(inp[0, 0], block).wait()

    if MODE == "float-index":

        @ttl.datamovement()
        def writer():
            with dfb.wait() as block:
                count = ttl.raw_element_read(block, 0, 0)
                for tile in range(4):
                    if count > tile:
                        pass

    elif MODE == "index-float":

        @ttl.datamovement()
        def writer():
            with dfb.wait() as block:
                count = ttl.raw_element_read(block, 0, 0)
                for tile in range(4):
                    if tile < count:
                        pass

    else:

        @ttl.datamovement()
        def writer():
            with dfb.wait() as block:
                count = ttl.raw_element_read(block, 0, 0)
                if count > 2:
                    pass


# FLOAT-INDEX: TTLangCompileError: error: cannot mix f32 and index operands; use a float literal, or ttl.read_index() to read a block element as an index
# FLOAT-INDEX-NEXT: --> {{.*}}comparison_float_index_invalid.py:{{[0-9]+}}:
# FLOAT-INDEX: if count > tile:

# INDEX-FLOAT: TTLangCompileError: error: cannot mix index and f32 operands; use a float literal, or ttl.read_index() to read a block element as an index
# INDEX-FLOAT-NEXT: --> {{.*}}comparison_float_index_invalid.py:{{[0-9]+}}:
# INDEX-FLOAT: if tile < count:

# FLOAT-INTEGER: TTLangCompileError: error: cannot mix f32 and i64 operands; use a float literal, or ttl.read_index() to read a block element as an index
# FLOAT-INTEGER-NEXT: --> {{.*}}comparison_float_index_invalid.py:{{[0-9]+}}:
# FLOAT-INTEGER: if count > 2:


if __name__ == "__main__":
    float_index_comparison(
        ttnn.from_torch(
            torch.zeros((32, 32), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
        )
    )
