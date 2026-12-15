#!/usr/bin/env python3
from source_overlay_v1 import main
from verify_delta_v1 import source_tree


if __name__ == '__main__':
    main(source_tree, 'delta', parent_source='source')
