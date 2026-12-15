/** @file
 * @brief 固定LLVM23 libc++比较器排序的设备索引实现；无编号次级比较。
 * @details 对应23.1.5非branchless introsort的分区、插入试探与堆后备顺序。
 * 使用显式栈消除递归；最多256项、初始深度16，不分配设备堆内存。
 */
/** @brief 按非负有限概率降序比较专家。 @param probabilities 原编号概率位。
 * @param left 左专家编号。 @param right 右专家编号。 @return 左概率是否严格较大。 */
bool qwen_order(const thread uint* probabilities, uint left, uint right) {
    return probabilities[left] > probabilities[right];
}
/** @brief 交换两个排序位置。 @param ids 索引数组。 @param a 左位置。 @param b 右位置。 */
void qwen_swap(thread uint* ids, uint a, uint b) {
    const uint value = ids[a];
    ids[a] = ids[b];
    ids[b] = value;
}
/** @brief 对三个指定位置稳定排序，等价于固定参考的非branchless三项排序。
 * @param ids 索引数组。 @param probabilities 概率位。 @param a 首位置。 @param b 中位置。 @param c 末位置。 */
void qwen_sort3(thread uint* ids, const thread uint* probabilities, uint a, uint b, uint c) {
    if (qwen_order(probabilities, ids[b], ids[a])) {
        qwen_swap(ids, a, b);
    }
    if (qwen_order(probabilities, ids[c], ids[b])) {
        qwen_swap(ids, b, c);
        if (qwen_order(probabilities, ids[b], ids[a])) {
            qwen_swap(ids, a, b);
        }
    }
}
/** @brief 稳定插入区间；预算8时模拟不完整插入试探的早退位置。
 * @param ids 索引数组。 @param probabilities 概率位。 @param first 首位置。
 * @param last 尾后位置。 @param trial 是否限制移动元素次数。 @return 是否完成整个区间。 */
bool qwen_insert(thread uint* ids, const thread uint* probabilities, uint first, uint last, bool trial) {
    const uint count = last - first;
    if (count < 2) {
        return true;
    }
    uint start = first + 1;
    if (trial && count > 5) {
        qwen_sort3(ids, probabilities, first, first + 1, first + 2);
        start = first + 3;
    }
    uint moved = 0;
    for (uint i = start; i < last; ++i) {
        const uint value = ids[i];
        if (!qwen_order(probabilities, value, ids[i - 1])) {
            continue;
        }
        uint hole = i;
        do {
            ids[hole] = ids[hole - 1];
            --hole;
        }
        while (hole > first && qwen_order(probabilities, value, ids[hole - 1]));
        ids[hole] = value;
        if (trial && count > 5 && ++moved == 8) {
            return i + 1 == last;
        }
    }
    return true;
}
/** @brief 与参考一致的堆尾元素上浮；相等时不移动。
 * @param ids 索引数组。 @param probabilities 概率位。 @param first 堆起点。 @param count 堆长度。 */
void qwen_sift_up(thread uint* ids, const thread uint* probabilities, uint first, uint count) {
    if (count < 2) {
        return;
    }
    uint hole = count - 1, parent = (hole - 1) / 2;
    const uint value = ids[first + hole];
    if (!qwen_order(probabilities, ids[first + parent], value)) {
        return;
    }
    do {
        ids[first + hole] = ids[first + parent];
        hole = parent;
        if (!hole) {
            break;
        }
        parent = (hole - 1) / 2;
    }
    while (qwen_order(probabilities, ids[first + parent], value));
    ids[first + hole] = value;
}
/** @brief 按参考选左侧并列子节点及下沉位置，不改变并列规则。
 * @param ids 索引数组。 @param probabilities 概率位。 @param first 堆起点。
 * @param count 堆长度。 @param start 起始父节点。 */
void qwen_sift_down(thread uint* ids, const thread uint* probabilities, uint first, uint count, uint start) {
    if (count < 2 || start > (count - 2) / 2) {
        return;
    }
    uint child = start * 2 + 1;
    if (child + 1 < count && qwen_order(probabilities, ids[first + child], ids[first + child + 1])) {
        ++child;
    }
    if (qwen_order(probabilities, ids[first + child], ids[first + start])) {
        return;
    }
    const uint value = ids[first + start];
    do {
        ids[first + start] = ids[first + child];
        start = child;
        if (child > (count - 2) / 2) {
            break;
        }
        child = child * 2 + 1;
        if (child + 1 < count && qwen_order(probabilities, ids[first + child], ids[first + child + 1])) {
            ++child;
        }
    }
    while (!qwen_order(probabilities, ids[first + child], value));
    ids[first + start] = value;
}
/** @brief 深度耗尽时执行固定参考的算术索引make_heap/Floyd pop_heap。
 * @param ids 索引数组。 @param probabilities 概率位。 @param first 区间起点。 @param last 尾后位置。 */
void qwen_heap_sort(thread uint* ids, const thread uint* probabilities, uint first, uint last) {
    const uint count = last - first;
    if (count < 2) {
        return;
    }
    const uint odd_count = count % 2 ? count : count - 1;
    for (int parent = (int(odd_count) - 2) / 2; parent >= 0; --parent) {
        qwen_sift_down(ids, probabilities, first, odd_count, uint(parent));
    }
    qwen_sift_up(ids, probabilities, first, count);
    for (uint length = count; length > 1; --length) {
        const uint top = ids[first];
        uint hole = 0;
        while (true) {
            uint child = hole * 2 + 1;
            if (child + 1 < length && qwen_order(probabilities, ids[first + child], ids[first + child + 1])) {
                ++child;
            }
            ids[first + hole] = ids[first + child];
            hole = child;
            if (child > (length - 2) / 2) {
                break;
            }
        }
        if (hole == length - 1) {
            ids[first + hole] = top;
        } else {
            ids[first + hole] = ids[first + length - 1];
            ids[first + length - 1] = top;
            qwen_sift_up(ids, probabilities, first, hole + 1);
        }
    }
}
/** @brief 分区并把等值放在枢轴左侧，返回右区间首位置。
 * @param ids 索引数组。 @param probabilities 概率位。 @param begin 区间起点。 @param end 尾后位置。
 * @return 下一个待排序区间首位置。 @pre 区间已按参考三项/九项规则选择枢轴。 */
uint qwen_partition_left(thread uint* ids, const thread uint* probabilities, uint begin, uint end) {
    const uint pivot = ids[begin];
    uint first = begin, last = end;
    if (qwen_order(probabilities, pivot, ids[last - 1])) {
        do {
            ++first;
        }
        while (!qwen_order(probabilities, pivot, ids[first]));
    } else {
        while (++first < last && !qwen_order(probabilities, pivot, ids[first])) {
        }
    }
    if (first < last) {
        do {
            --last;
        }
        while (qwen_order(probabilities, pivot, ids[last]));
    }
    while (first < last) {
        qwen_swap(ids, first, last);
        do {
            ++first;
        }
        while (!qwen_order(probabilities, pivot, ids[first]));
        do {
            --last;
        }
        while (qwen_order(probabilities, pivot, ids[last]));
    }
    if (begin != first - 1) {
        ids[begin] = ids[first - 1];
    }
    ids[first - 1] = pivot;
    return first;
}
/** @brief 分区并把等值放在枢轴右侧，记录是否无需交换。
 * @param ids 索引数组。 @param probabilities 概率位。 @param begin 区间起点。 @param end 尾后位置。
 * @return x为枢轴位置，y为已分区标志。 @pre 区间已按参考规则选择枢轴。 */
uint2 qwen_partition_right(thread uint* ids, const thread uint* probabilities, uint begin, uint end) {
    const uint pivot = ids[begin];
    uint first = begin, last = end;
    do {
        ++first;
    }
    while (qwen_order(probabilities, ids[first], pivot));
    if (first == begin + 1) {
        while (first < last && !qwen_order(probabilities, ids[--last], pivot)) {
        }
    } else {
        do {
            --last;
        }
        while (!qwen_order(probabilities, ids[last], pivot));
    }
    const bool already = first >= last;
    while (first < last) {
        qwen_swap(ids, first, last);
        do {
            ++first;
        }
        while (qwen_order(probabilities, ids[first], pivot));
        do {
            --last;
        }
        while (!qwen_order(probabilities, ids[last], pivot));
    }
    if (begin != first - 1) {
        ids[begin] = ids[first - 1];
    }
    ids[first - 1] = pivot;
    return uint2(first - 1, uint(already));
}
/** @brief 固定LLVM23全量索引排序，不使用partial_sort或编号次级比较。
 * @param ids 初始为0..count-1的数组，返回全量参考顺序。 @param probabilities 非负有限概率位。
 * @param count 专家数，介于1和256。 @return 内部栈范围是否有效。 */
bool qwen_argsort(thread uint* ids, const thread uint* probabilities, uint count) {
    uint4 pending[17];
    uint size = 1;
    pending[0] = uint4(0, count, 2 * (31u - clz(count)), 1);
    while (size) {
        const uint4 frame = pending[--size];
        uint first = frame.x, last = frame.y, depth = frame.z;
        const bool leftmost = bool(frame.w);
        while (true) {
            const uint length = last - first;
            if (length < 24) {
                qwen_insert(ids, probabilities, first, last, false);
                break;
            }
            if (!depth) {
                qwen_heap_sort(ids, probabilities, first, last);
                break;
            }
            --depth;
            const uint middle = first + length / 2;
            if (length > 128) {
                qwen_sort3(ids, probabilities, first, middle, last - 1);
                qwen_sort3(ids, probabilities, first + 1, middle - 1, last - 2);
                qwen_sort3(ids, probabilities, first + 2, middle + 1, last - 3);
                qwen_sort3(ids, probabilities, middle - 1, middle, middle + 1);
                qwen_swap(ids, first, middle);
            } else {
                qwen_sort3(ids, probabilities, middle, first, last - 1);
            }
            if (!leftmost && !qwen_order(probabilities, ids[first - 1], ids[first])) {
                first = qwen_partition_left(ids, probabilities, first, last);
                continue;
            }
            const uint2 partition = qwen_partition_right(ids, probabilities, first, last);
            if (partition.y) {
                const bool left_done = qwen_insert(ids, probabilities, first, partition.x, true);
                const bool right_done = qwen_insert(ids, probabilities, partition.x + 1, last, true);
                if (right_done) {
                    if (left_done) {
                        break;
                    }
                    last = partition.x;
                    continue;
                }
                if (left_done) {
                    first = partition.x + 1;
                    continue;
                }
            }
            if (size == 17) {
                return false;
            }
            pending[size++] = uint4(partition.x + 1, last, depth, 0);
            last = partition.x;
        }
    }
    return true;
}
