可选的 Triton 导入路径：当依赖项可能缺失时，避免在内核签名中使用严格的 tl.constexpr 类型检查，以减少静态检查器产生的冗余提示。
性能分析封装器应在 finally 代码块中始终禁用_record_memory_history，防止残留 CUDA 钩子。
安装 Manim 需要系统依赖包 libpango1.0-dev（提供 pangocairo.pc）；仅安装 pango1.0-tools 不足以完成 manimpango 的编译构建。
在本代码库中，将基准测试标志 --enable-cudagraph 与编译图模式（torch.compile/inductor）结合使用时，可能触发嵌套 CUDA 图捕获运行时错误；建议仅使用编译模式或避免双重图捕获。
在 WSL/Linux 系统下，setup.py 不可向 gcc 传递 Windows 平台的 / O2 编译参数；应使用适配平台的 C++ 编译标志（Windows 系统使用 / O2，其他系统使用 - O3）。
在张量异常消失的 WSL 环境（PyTorch 2.11.0+cu126，nvcc 12.6）中，setup.py 的 build_ext 命令目前会导致 nvcc 崩溃并返回退出码 132（非法指令）；项目可通过 --no-try-load-extension 回退方案正常运行，且测试用例可通过。