# SIMD启用时正确区分工作区预留和活跃资源

`MetalMatvec::create`会将工作区额度预扣到resident。此前`enable_activation_simd`
要求resident为0，将合法的8MiB空闲额度当作活跃数据，导致显式workspace候选在创建时拒绝。
修正后要求resident恰等于工作区预留；实际向量／权重仍增加resident，继续拒绝启用。
健康、无层事务、非融合约束和原错误保持。cache=0时与旧条件相同。
