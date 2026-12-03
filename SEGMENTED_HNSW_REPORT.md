# Faiss-SegFANN 统一队列分段 HNSW 技术报告

本报告用“逐段版”指提交 `40093a7` 中原有的分段 HNSW，用“统一版”指当前实现。两版都保存一份全局向量库、按属性组织各层邻接，并为每个点只采样一次层高。统一版把相关属性段放入同一次多入口遍历，在按全局 ID 判重后计算距离，并针对严格过滤加入有限桥接和 EQUAL 小组精确搜索。六数据集复测读取两版共用的索引文件。 [源码](faiss/IndexHNSWSegmented.cpp) · [六数据集实验](#9-六数据集基准及结果)

## 1. 从 SegFANN 到分段 HNSW

SegFANN 的核心是把**每条边归到一个属性段**。以带 `A` 和 `B` 的点为例，A 段里的边连接带 A 的点，B 段里的边连接带 B 的点。插入和反向边剪枝分别在每一段内处理。按此前实现记录，Vamana 版使用 robust prune，标签入口靠近该属性的向量质心。Faiss 版本复用 HNSW 的候选搜索和剪枝，每个属性段维护自己的最高层入口，并把分段规则应用到从第 0 层到最高层的所有层。 [Faiss 建图入口](faiss/IndexHNSWSegmented.cpp#L320)

| 设计点 | Faiss-SegFANN 实现 |
| --- | --- |
| 对外接口 | 一个 `IndexHNSWSegmentedFlat`，查询与结果使用全局 ID |
| 图的存储 | 一个标签对应一个原生 `HNSW` 图对象，图内用紧凑的段内 ID |
| 向量的存储 | 全部标签共用一个 float32 `IndexFlat` |
| 高层成员 | 全局点只采样一次最大层，所属全部属性段共用这个层高 |
| 邻居预算 | 每个点的每个属性段单独限额，底层最多 `2M`，每一高层最多 `M` |
| 查询 | 每层一个所有选中段共用的待扩展队列，按全局 ID 合并和判重 |

例如 `M=10`，某点带三个标签且最高层为 2，则层 0 有三份最多 20 个邻居的段，层 1 和层 2 各有三份最多 10 个邻居的段。各层合计最多 120 个槽位，实际边数由该层同标签的点数和剪枝决定。一个全局邻居可以同时出现在多个标签段。实验报告中的平均度按实际存储的边计数。 [段定义](faiss/IndexHNSWSegmented.h) · [HNSW 邻接布局](faiss/impl/HNSW.cpp)

## 2. 数据结构与邻接定位

| 结构 | 保存的内容 | 查询时的用途 |
| --- | --- | --- |
| `storage_` | 按全局 ID 排列的向量 | 根据全局 ID 算向量距离 |
| `levels_[id]` | 全局点的最高层，从 0 起算 | 决定初始点从哪一层加入搜索 |
| `segments_` | 按标签排序的段，每段有 `graph` 和 `ids` | 访问原生 HNSW 图和段内到全局的映射 |
| `segments_by_label_` | 紧凑标签 ID 到段指针的直接查找表 | 由查询标签定位图和入口 |
| `point_offsets_`、`point_labels_`、`point_local_ids_` | 按点组织的连续成员关系，后两列逐项对应 | 展开点时从全局 ID 定位相关段的局部 ID |
| `label_set_order_` | 按完整标签集合字典序排列的全局 ID | 二分查找 EQUAL 的全部匹配点 |

例如要展开全局点 42 的 B 段，先取 `point_offsets_[42]` 和 `point_offsets_[43]` 作为成员关系区间的起止下标，遍历区间找到标签 B 并读出段内 ID `local42`。在 B 图中用 `graph.offsets[local42]` 找到这个点的邻接起始位置，加上当前层的累计槽位偏移，便可顺序读取这一层。循环读到层边界或 `-1` 为止，每个段内邻居再用 B 段的 `ids[]` 转回全局 ID。入口也是用 `ids[graph.entry_point]` 得到全局 ID。 [成员关系](faiss/IndexHNSWSegmented.cpp#L259) · [搜索展开](faiss/IndexHNSWSegmented.cpp#L881)

属性 ID 支持完整的 `uint32_t` 范围。小于 65,536 的已建属性用数组直接索引，数组只扩到实际存在的最大紧凑 ID。稀疏大 ID 在排序段表上二分。展开时选中一段或两段会走模板特化的整数比较，选中更多段则使用查询自己的紧凑标签表及稀疏标签二分。过滤测试也可以直接读点的有序标签切片。 [全局段查找](faiss/IndexHNSWSegmented.cpp#L228) · [查询段查找](faiss/IndexHNSWSegmented.cpp#L687)

以 64 位进程为例，若有 `N` 个点、`S` 条去重后的点与标签成员关系、`N_labeled` 个带标签的点，则成员关系数组的有效载荷约为 `8(N+1) + 8S` 字节，EQUAL 目录为 `4N_labeled` 字节，全局层高为 `4N` 字节。直接查找表最多 512 KiB，段内到全局的 ID 数组约为 `8S` 字节。向量、原生 HNSW 图、分配器容量和每线程临时空间另计。 [索引成员定义](faiss/IndexHNSWSegmented.h)

## 3. 建图、追加与持久化

1. **规范化输入。** `add_with_labels` 按输入顺序分配全局 ID，将每点标签排序去重。紧凑标签用向量分桶，大 ID 用有序记录分组，同时记录新点的成员关系位置。无标签向量由 `add()` 写入共享向量库，可以用无过滤入口检索。 [输入处理](faiss/IndexHNSWSegmented.cpp#L313)
2. **采样全局层高。** 对每个新点调用一次 `level_sampler_.random_level()`，得到最高层 `L`。把该点放到每个属性段时，统一写入原生 HNSW 使用的层数 `L+1`，并以 `preset_levels=true` 调用原生建图接口。一个 `L=2` 的 A、B 点会同时出现在 A、B 图的第 0、1、2 层。 [层高采样和建图](faiss/IndexHNSWSegmented.cpp#L410)
3. **在段内建边。** 每个段使用其自身的局部 ID 和入口。原生 `hnsw_add_vertices_deterministic` 先按层高分桶，从最高桶开始。每个子批先从已经连接的图中找邻居并生成正向边，再按目标点和层合并反向边，同一个目标的更新交给一个线程。剪枝依次考虑近邻，如果候选与已选邻居的距离比它与当前建边点的距离更近，便可舍弃这个重复覆盖方向。距离适配器把段内 ID 转向全局向量库。`efConstruction` 控制建边搜索宽度，`M` 控制槽位，也用于初始化层高分布。 [建图调用](faiss/IndexHNSWSegmented.cpp#L420) · [原生建图](faiss/IndexHNSW.cpp#L82) · [原生剪枝](faiss/impl/HNSW.cpp#L245)
4. **追加时统一提交。** 新点可能触发旧点的反向边剪枝，因此在暂存副本上修改受影响的段。已有 EQUAL 目录与新批次的排序结果做归并。成功后再发布段表和新增成员关系。建图异常时恢复共享向量的有效长度和层高随机状态。小批高频追加可能多次复制大段，也可能反复归并目录。 [追加与异常处理](faiss/IndexHNSWSegmented.cpp#L368)
5. **沿用 `IHsF` 文件格式。** 磁盘文件保存索引参数、向量、全局层高、采样器随机状态和每段 HNSW 数据及其 ID 映射。载入时校验成员与边的层高约束，再重建直接查找表、点成员关系和 EQUAL 目录。因此已有索引可直接复测，运行时目录仍占内存。克隆索引可以共享已发布的只读段，追加时才暂存受影响的图。 [写入](faiss/impl/index_write.cpp#L906) · [读取](faiss/impl/index_read.cpp#L2635) · [克隆](faiss/clone_index.cpp#L358)

## 4. 查询参数与过滤规划

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `d`、`metric` | `d` 必填，`METRIC_L2` | float32 向量，支持 L2 和内积 |
| `M` | 32 | 单点单属性段的出边预算，支持 2 到 1024 |
| `efConstruction` | 40 | 建图候选宽度，每个段使用同一配置 |
| `n`、`k` | 调用传入 | 批查询条数和每条查询的返回长度 |
| `mode`、`labels` | `Any`、空 | 标签列表配合 OR、AND 或 EQUAL 模式使用 |
| `filter_expression` | 空 | 若传表达式则将 `labels` 留空 |
| `efSearch` | 16 | 图路径的底层共享保留宽度取 `min(N, max(k, efSearch))`，也参与 EQUAL 选路 |
| `bounded_queue` | true | 启用候选堆的周期清理 |
| `check_relative_distance` | true | 选择距离终止条件或出队步数预算 |
| `sel` | 空 | 可附加一个接收全局 ID 的 Faiss `IDSelector` |

同一次批量 `search(n, …)` 共享一份过滤条件，规划执行一次。未传分段搜索参数的调用走 `IndexFlat` 精确搜索。表达式接受十进制标签、`&`、`|`、表示 OR 的逗号和括号。`&` 比 OR 优先，解析器限制括号嵌套深度。全标签集合等值通过 `Equal` 模式表达。 [参数定义](faiss/IndexHNSWSegmented.h) · [HNSW 默认参数](faiss/impl/HNSW.h#L54) · [解析器](faiss/IndexHNSWSegmented.cpp#L154)

| 传入条件 | 参与导航的标签段 | 候选合格条件 |
| --- | --- | --- |
| `Any({A,B})` | A、B 中所有存在的段 | 至少包含一个查询标签 |
| `All({A,B})` | A、B 中成员数较少的段，任意标签缺失则无结果 | 同时包含 A、B，可以附带其他标签 |
| `Equal({A,B})` | 查完整标签集合目录，图路径使用成员数较少的段 | 标签集合恰好为 A、B |
| `(A\|B)&C` | 比较 A、B 两段成员数之和与 C 段成员数，从两种覆盖里选较小的一种 | 完整表达式为真 |

表达式递归选覆盖段。OR 合并可满足分支的覆盖段。AND 要求各子式都有可能满足，并从中选覆盖成员数估计最小的一个。比如 A 段有 400 点、B 段有 600 点、C 段有 200 点，`(A|B)&C` 选择 C 段，候选还要拥有 A 或 B 才能入队。A 和 B 重叠时成员数之和会重复计数，它只影响路线选择。这个规则保证每个真匹配点属于至少一个选中段，实际能否访问到它还取决于图边和搜索预算。 [表达式规划](faiss/IndexHNSWSegmented.cpp#L123) · [搜索入口](faiss/IndexHNSWSegmented.cpp#L1029)

**过滤判定在计算候选距离和入队之前。** 先检查可选的 `IDSelector`，再用全局点的完整标签集合判断谓词。纯 OR 且没有 `IDSelector` 时，段成员关系已经蕴含谓词，允许跳过逐点标签测试。入口也按相同语义检查。结果不足 `k` 时，剩余槽位填 `-1` 和度量对应的中性值。 [谓词判断](faiss/IndexHNSWSegmented.cpp#L585) · [结果输出](faiss/IndexHNSWSegmented.cpp#L968)

## 5. 多入口统一搜索

一次查询从规划后的所有段取入口，一起参与每一层搜索。例如查询 A OR B，先收集 A、B 的入口。在底层弹出一个同时带 A、B 的点时，把它的 A、B 两段邻居都送入同一套全局判重和候选逻辑。若两段同时指向全局点 42，当层只给点 42 计算一次候选距离。 [多段遍历](faiss/IndexHNSWSegmented.cpp#L575)

逐段版对每个选中段单独调用原生 `HNSW::search`，每段独立用 `efSearch` 找局部 top-k，返回后再把 ID 转回全局并合并。统一版在遍历时即可从 A 段经由共同成员进入 B 段，并让同一全局候选只参与一次当层过滤与打分。 [逐段版搜索](https://github.com/TurboChemtank/faiss-SegFANN/blob/40093a7b545a4c2d909650ef1551b7b0d3be75e4/faiss/IndexHNSWSegmented.cpp#L372)

1. **收集合格起点。** 各选中段的原生入口先过过滤。严格模式通常会沿每段的成员表额外找最多 `max(k,8)` 个合格起点。EQUAL 大组先在目录里按组内位置均匀选至多 16 个起点，只要这些起点或原生入口中已有合格点，就跳过补扫。起点跨段去重，再按全局层高从高到低排序。找不到起点时直接返回空结果。 [起点生成](faiss/IndexHNSWSegmented.cpp#L604)
2. **从高层开始。** 到达某个起点自己的最高层时，把它加入当层候选堆，同时带入上一层保留的优胜点。高层宽度取 `min(ef, 选中段数, 8)`，主要用于导航。进入底层时重新注入所有已收集合格起点，低层入口和高层未保留的入口仍有机会展开。 [层间传递](faiss/IndexHNSWSegmented.cpp#L765)
3. **用两个向量堆维护同一次遍历。** `frontier` 的堆顶是下一个最值得扩展的点，`best` 的堆顶是当前保留结果里最差的点。`best` 的容量即当层宽度。入口进入 `frontier`，普通候选在过过滤且足以改善 `best` 时入堆。L2 优先小距离，内积优先高分，并用全局 ID 处理分数相同的顺序。 [堆操作](faiss/IndexHNSWSegmented.cpp#L709)
4. **逐点展开。** 从 `frontier` 弹出当前最佳候选，找它自己的所有相关段，按第 2 节的偏移读当前层邻接。过滤和判重均以全局 ID 为准。合格邻居四个一批计算距离，末尾不足四个用标量路径。 [扩展与计分](faiss/IndexHNSWSegmented.cpp#L831)
5. **停止和输出。** 默认当 `best` 已满、队首也比其最差元素更差时停止当前层。关闭 `check_relative_distance` 时改为按 `max(当层宽度, 初始队列长度)` 限制出队次数，也可在队列耗尽时提前结束。`bounded_queue=true` 时，候选堆超过 `2 × 当层宽度 + 起点数` 就移除已无法改善结果的元素并重建堆。底层结束后对 `best` 取排序后的前 `k`。 [停止与清理](faiss/IndexHNSWSegmented.cpp#L812)

## 6. 严格过滤下的断路与桥接

假设 A 图里有 `x → u → y`。x、y 同时带 A 和 B，u 只有 A。搜索 A AND B 时，x 和 y 合格，u 会被过滤。即使原 A 图连通，按谓词只保留合格节点后，这条连接仍会断开。原始 HNSW 的出边也经过定向选择和剪枝，所有匹配点能否从合格入口到达，要看实际边结构。 [桥接实现](faiss/IndexHNSWSegmented.cpp#L919)

统一版在严格过滤的**底层**做有限邻接探查。展开一个合格点时，最多记录 16 个直接不合格邻居。若一跳新增的合格点少于 4 个，则扫描这些桥接点在同样选中段里的邻接。扫描过程中若仍缺候选，允许登记下一层不合格点，数组累计最多 32 个条目。两跳处理结束后若新增合格点仍少于 4 个，再检查这些第二批桥接点，以发现最远三跳的合格点。桥接点仅用于读取邻接，始终没有距离分数，也没有进入候选堆或返回结果。已展开的桥接点在当前层只处理一次。 [底层扩展控制](faiss/IndexHNSWSegmented.cpp#L812)

这项设计增加了稀疏子图里的可达范围，也会读取额外边。逐段版使用原生 HNSW 的选择器过滤结果，仍可给不合格点算距离并沿它们继续导航。统一版只通过有限桥接探查这些点的邻接。若需要跨过的间隔超出桥接预算、覆盖段缺少相应边，或者入口分布有限，增大 `efSearch` 后仍可能出现召回平台。YFCC AND 的实测峰值见第 9 节。 [逐段版的原生遍历](https://github.com/TurboChemtank/faiss-SegFANN/blob/40093a7b545a4c2d909650ef1551b7b0d3be75e4/faiss/impl/HNSW.cpp#L1568) · [YFCC AND 曲线](benchmark-results/six_yfcc_and_unified.csv)

## 7. EQUAL 快速路径与 YFCC 的 QPS 回升

`label_set_order_` 将所有非空标签集合按完整字典序排列。EQUAL 用 `equal_range` 得到匹配区间，设区间大小为 `G`。满足下式时，只对该区间全部合格向量计算距离并取精确 top-k。否则，从匹配组中取最多 16 个均匀分布的起点，再走统一队列。额外 `IDSelector` 对两条路径都有效。 [EQUAL 选路](faiss/IndexHNSWSegmented.cpp#L604) · [精确计分](faiss/IndexHNSWSegmented.cpp#L747)

```text
cutoff = min(2048, max(128, 4 × efSearch))
G ≤ max(k, cutoff) 时，对 EQUAL 匹配组直接计分
```

YFCC 的 1,000 条 EQUAL 查询中，`efSearch` 从 192 增至 512 时，走精确路径的查询由 551 条增至 978 条。虽然每条查询平均距离计算数由 302.9 增至 730.7，这些小组的搜索省掉了图邻接访问、候选判重和桥接，并用批量距离计算取代不规则的图扩展。实测 QPS 由约 1.53 万升至 7.98 万，约为原来的 5.21 倍。到 512 档后阈值已到 2,048，后续仍是同样 978 条走精确路径，其余 22 条继续走图。宽度继续增大时，这部分图搜索开销仍可能增加。表中距离数、QPS 和召回率取自全量复测 CSV，路径条数按查询标签在 base 中的等值组大小及阈值统计。 [YFCC EQUAL 全量明细](benchmark-results/six_yfcc_equal_unified.csv)

| efSearch | 匹配组大小阈值 | 精确路径查询数 | 平均距离次数 | Recall@10 | QPS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 192 | 236 | 97.0 | 66.49% | 25,891 |
| 128 | 512 | 421 | 207.1 | 81.99% | 16,533 |
| 192 | 768 | 551 | 302.9 | 88.84% | 15,317 |
| 256 | 1,024 | 667 | 397.9 | 92.99% | 17,928 |
| 384 | 1,536 | 858 | 580.8 | 97.20% | 43,201 |
| 512 | 2,048 | 978 | 730.7 | 99.80% | 79,807 |
| 768 | 2,048 | 978 | 737.0 | 99.80% | 76,520 |
| 3,072 | 2,048 | 978 | 758.3 | 99.87% | 59,452 |

## 8. 搜索热路径的优化与取舍

- **连续数据。** 入口查找由紧凑向量和稀疏二分完成。点成员关系直接给出局部 ID，邻接在原生 HNSW 数组中连续扫描。搜索展开无需构造邻居容器或查哈希表。 [数据结构](faiss/IndexHNSWSegmented.h) · [展开循环](faiss/IndexHNSWSegmented.cpp#L881)
- **版本化访问标记。** 每个工作线程使用一张 `uint16_t` 数组，以全局 ID 为下标。每层推进版本，并区分合格已访问、已拒绝和桥接三种状态。版本即将溢出时统一清零。工作线程的标记表按它处理过的索引最大规模复用，有效载荷约为每点 2 字节。 [临时空间](faiss/IndexHNSWSegmented.cpp#L531)
- **减少重复工作。** OR 各段共有一个预算和一张当层访问表。多标签重合的邻居当层只计分一次。模板区分单段、双段和多段，也区分可跳过过滤的 OR 与需要检查谓词的搜索。四路距离接口复用底层 CPU 实现，扫描邻接时凑满四个就提交。 [搜索分派](faiss/IndexHNSWSegmented.cpp#L989) · [距离计算](faiss/IndexHNSWSegmented.cpp#L831)
- **线程与分配。** 每线程复用候选堆、结果堆、起点和层间缓存。单查询直接使用调用线程，同过滤的多向量批量搜索用 OpenMP guided 调度。基准的过滤条件逐查询变化，因此由外部 16 个线程分派单查询，规划及搜索成本都计入吞吐。 [线程实现](faiss/IndexHNSWSegmented.cpp#L725) · [基准源码](benchs/bench_hnsw_segmented.cpp)
- **实测试过的变体。** 对照过只扫一跳、至多检查 8 或 16 个直接桥接点、扫描 AND 的所有必需段，以及将整批合格邻居收集完后再预取。整批预取在当前机器的 OR 试验中未提高 QPS，AND 扫描所有必需段也增加了开销。最终保留覆盖段规划、即时四路计分和小预算触发的至多三跳桥接。 [变体原始数据](benchmark-results/)

每次主循环的代价由访问点的成员关系、选中段的边、过滤谓词和实际打分点决定。堆插入和弹出的常规代价随堆大小对数增长，候选堆周期清理会额外扫描当前堆。EQUAL 的精确路径对 `G` 个向量计算距离，在向量维度为 `d` 时计分约为 `O(Gd)`，再用有界堆选 top-k，比较次数至多为 `O(G log(max(k,2)))`。 [堆实现](faiss/IndexHNSWSegmented.cpp#L552) · [输出排序](faiss/IndexHNSWSegmented.cpp#L968)

## 9. 六数据集基准及结果

两个版本共用已建索引和全量查询，在同一 NUMA 节点绑定 16 个线程，沿用各组 bounded 配置和 efSearch 网格，非 arXiv 的 OR 补测 512 和 1024。OR 和 AND 用表达式接口，EQUAL 用标签数组。计时包括逐查询参数复制、解析和搜索，索引载入、表达式字符串的预生成、热身与结果验证在计时外。GT 使用 DiskANN 头部后的 ID 数组。Recall@10 用合计命中的 GT 数除以合计有效 GT 数。程序逐个核查返回 ID 是否满足谓词，以及每条结果内是否有重复。整套 A/B 复测共 500 个数据点，各版 250 个。 [复测脚本](benchmark-results/run_six.py) · [基准源码](benchs/bench_hnsw_segmented.cpp) · [逐档明细](docs/benchmarks/unified/search_details.csv)

下表是两版复用的索引配置。构建时间是历史 16 线程实测，当前复测只读索引。平均底层出边按所有段的实际出边数除以全局向量数，大小指序列化文件。相同 `efSearch` 在逐段版按段生效，在统一版由选中段共享，因此吞吐以相同召回率来比较。 [索引清单](docs/benchmarks/unified/indexes.json)

| 数据集 | M | efConstruction | 构建秒数 | 平均底层出边 | 索引文件 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| YFCC | 4 | 80 | 251.70 | 54.26 | 1,261.70 |
| LAION1M | 18 | 100 | 61.56 | 25.03 | 2,213.42 |
| arXiv | 10 | 160 | 47.98 | 38.88 | 440.46 |
| TripClick | 18 | 120 | 65.12 | 19.61 | 3,288.67 |
| YT-Audio | 10 | 80 | 240.41 | 24.73 | 3,960.98 |
| YT-Video | 10 | 100 | 197.93 | 7.97 | 4,210.99 |

下表中 QPS 比值为同召回下统一版除以逐段版。用实测非支配点之间的 `log(QPS)` 插值。横线表示至少一版的实测范围未覆盖该档位。图中保留 Recall@10 至少 0.60 的实测点。 [六数据集对比图](docs/benchmarks/unified/all_datasets.png) · [绘图数据](docs/benchmarks/unified/curve_points.csv) · [汇总脚本](benchmark-results/publish_six.py)

| 数据集 | 逻辑 | 查询数 | 旧版最高召回 | 新版最高召回 | R=.90 | R=.95 | R=.99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yfcc | OR | 1000 | 98.160% | 97.910% | 5.07× | 4.21× | — |
| yfcc | AND | 1000 | 96.290% | 88.900% | — | — | — |
| yfcc | EQUAL | 1000 | 91.510% | 99.870% | — | — | — |
| LAION1M | OR | 1000 | 99.720% | 99.750% | — | 1.55× | 1.48× |
| LAION1M | AND | 1000 | 99.550% | 99.350% | — | 1.42× | 0.99× |
| LAION1M | EQUAL | 1000 | 99.550% | 99.690% | — | 1.15× | 1.12× |
| arxiv | OR | 132687 | 99.723% | 99.619% | — | 1.82× | 1.68× |
| arxiv | AND | 69282 | 99.718% | 99.529% | — | 2.61× | 2.57× |
| arxiv | EQUAL | 56380 | 99.566% | 100.000% | — | 3.97× | 7.88× |
| tripclick | OR | 1000 | 99.980% | 99.980% | 1.24× | 1.23× | 1.17× |
| tripclick | AND | 1000 | 99.830% | 99.500% | 1.25× | 1.57× | 1.86× |
| tripclick | EQUAL | 1000 | 99.660% | 99.970% | 1.29× | 1.87× | 3.65× |
| ytb_audio | OR | 1000 | 96.260% | 96.650% | 3.89× | 3.42× | — |
| ytb_audio | AND | 1000 | 96.340% | 95.500% | 0.66× | 0.40× | — |
| ytb_audio | EQUAL | 1000 | 93.570% | 97.200% | 0.87× | — | — |
| ytb_video | OR | 200 | 82.700% | 83.150% | — | — | — |
| ytb_video | AND | 200 | 80.800% | 80.050% | — | — | — |
| ytb_video | EQUAL | 200 | 81.250% | 86.400% | — | — | — |

arXiv 的 OR、AND、EQUAL 在 99% 召回处分别达到 1.68×、2.57×、7.88× QPS。YFCC OR 在 90% 召回处为 5.07×，EQUAL 峰值从 91.51% 升至 99.87%。YFCC AND 的峰值由 96.29% 降至 88.90%，YT-Audio AND 在 90% 和 95% 召回处的 QPS 分别是逐段版的 0.66× 和 0.40×。这两组 AND 是当前覆盖段与桥接方案需要重点检查的场景。arXiv EQUAL 表中的 100.000% 为显示精度舍入。 [全量实验记录](docs/benchmarks/unified/search_details.csv)

## 10. C++ 调用与验证

```cpp
#include <faiss/IndexHNSWSegmented.h>
#include <faiss/index_io.h>

faiss::IndexHNSWSegmentedFlat index(2, 10);
index.efConstruction = 160;
const float base[] = {0, 0, 1, 0, 3, 1};
index.add_with_labels(3, base, {{7}, {7, 12}, {12}});

faiss::SearchParametersHNSWSegmented params;
params.filter_expression = "(7 | 21) & 12";
params.efSearch = 32;

const float query[] = {1, 0};
float distances[2];
faiss::idx_t ids[2];
index.search(1, query, 2, distances, ids, &params);
// ids == {1, -1}
faiss::write_index(&index, "example.index");
```

对 EQUAL 查询可改为 `params.mode = faiss::HNSWSegmentFilterMode::Equal`、`params.labels = {7, 12}` 并清空 `params.filter_expression`。生产批量调用可以按过滤条件分组，或像基准一样并行调用各自带参的单向量查询。 [接口定义](faiss/IndexHNSWSegmented.h)

现有测试覆盖多入口合并、各层邻边的同标签与层高约束、独立的高层属性段、嵌套表达式、OR、AND、EQUAL、外部选择器、内积、缺省结果填尾及序列化后追加。可以在 CPU Release 构建中用以下命令执行对应测试。 [测试源码](tests/test_hnsw_segmented.cpp)

```bash
cmake -S . -B build \
  -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_MKL=OFF -DFAISS_ENABLE_EXTRAS=OFF \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target faiss_test -j 8
OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 \
  build/tests/faiss_test --gtest_filter='HNSWSegmented.*'
```
