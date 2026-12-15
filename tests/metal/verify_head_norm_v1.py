from source_overlay_v1 import verify

OVERLAYS = {'include/engine/metal_matvec.hpp', 'src/metal/matvec.cpp', 'src/metal/matvec.metal',
            'include/engine/metal_head_norm.hpp', 'include/engine/metal_gdn_cache.hpp', 'src/metal/head_norm.metal',
            'tests/metal/head_norm.cpp', 'tests/metal/gdn_cache.cpp', 'cmake/metal-matvec.cmake'}


def source_tree(source, parent, overlays):
    return verify(source, parent, overlays, OVERLAYS)
