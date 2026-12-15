from source_overlay_v1 import verify

OVERLAYS = {'include/engine/metal_matvec.hpp', 'src/metal/matvec.cpp', 'src/metal/matvec.metal',
            'include/engine/metal_gdn_gates.hpp', 'src/metal/gdn_gates.metal', 'tests/metal/gdn_gates.cpp',
            'cmake/metal-matvec.cmake'}


def source_tree(source, parent, overlays):
    return verify(source, parent, overlays, OVERLAYS)
