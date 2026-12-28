# F3008 双文件版维护说明

这里是旧版加载器的可选源码补丁。当前仓库默认的单文件模型已在转换阶段将 W2.25 权重存入每层，不导入本目录，也不需重复写盘。

旧版需要原有的 Preview-Mix3.basalt、原始 MXFP4 GGUF、layout.json、冻结的 map.npz 和 W2.25 码表。不要从网上下载陌生缓存。此处不分发旧版模型或二进制文件。

1. 先备份旧版程序和校验清单。在旧版 small4.cu 引入 rare.cuh 后引入 rare_bind.cuh。沿用原有编译选项，输出 small4_cache.dll，确认同时导出 rare_bind 与 rare_put。前者只绑定地址，后者在首次生成时写入。
2. 将 cold_cache.py 放在旧版 Fidelity 目录。将旧版 small4.py 的 DLL 加载路径指向 small4_cache.dll。保留 triplan.py 里的原有 prepare 与 plan_mix 函数，用下列代码替换原 fill，再按原安装方式更新改动文件的 files.json 校验值。

```python
def fill(r, hot, cold):
    from cold_cache import fill_cached
    prepare(r)
    fill_cached(r, hot, cold, root)
```

3. 首次加载预留至少 10.76 GiB 和系统运行空间。生成的 F3008-W2-v1.cold 按层号、专家编号升序排列。完成刷新后原子提交 JSON 清单。后续启动检查路由、输入文件标识、布局、码表、编码器及缓存内容 SHA-256，直接通过只读映射绑定各专家。缺失或失效时重新生成。不能排除系统换页或驱动写入。

验收时在相同硬件和相同采样参数下比较修改前后固定提示的输出。第二次加载检查缓存修改时间、进程写入量和输出。缓存与清单仅保存在使用者的机器上。
