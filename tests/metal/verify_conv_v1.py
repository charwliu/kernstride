from source_overlay_v1 import verify

OVERLAYS = {'include/engine/metal_matvec.hpp', 'src/metal/matvec.cpp', 'src/metal/matvec.metal',
            'include/engine/metal_conv.hpp', 'src/metal/conv.metal', 'tests/metal/conv.cpp',
            'cmake/metal-matvec.cmake'}


def source_tree(source, parent, overlays):
    return verify(source, parent, overlays, OVERLAYS)
