from source_overlay_v1 import verify

OVERLAYS = {'include/engine/metal_matvec.hpp', 'src/metal/matvec.cpp', 'src/metal/matvec.metal',
            'src/metal/silu.metal', 'tests/metal/silu.cpp', 'cmake/metal-matvec.cmake'}


def source_tree(source, parent, overlays):
    return verify(source, parent, overlays, OVERLAYS)
