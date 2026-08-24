  # RM 装甲板检测程序

  ## 简介
  基于阶段一训练的 YOLO11 模型，在 C++ 中完成 RoboMaster 装甲板检测，
  并提取装甲板中心点。支持图片、视频、摄像头输入。

  ## 功能特性
  - 使用 ONNX Runtime 加载 yolo11 模型（imgsz=640，6 类）
  - 检测装甲板并画出检测框、类别、置信度
  - 灯条法提取装甲板中心点（灯条不足时回退框中心）
  - 支持单张图片 / 多张图片 / 视频 / 摄像头
  - 视频模式显示 FPS、空格暂停、保存输出视频

  ## 环境依赖
  - Ubuntu（或 Linux）
  - CMake >= 3.10
  - C++17 编译器（gcc）
  - OpenCV（C++ 开发版）
  - ONNX Runtime C++ 库（1.29.0，解压放在项目根目录）

  ## 编译方式
  mkdir -p build && cd build
  cmake ..
  make

  ## 运行方式
  ./build/detect                      # 处理当前目录所有图片
  ./build/detect 图片.jpg             # 处理单张图片
  ./build/detect 视频.mp4             # 处理视频（空格暂停，q 退出）
  ./build/detect 0                    # 摄像头（需连接摄像头）
  ./build/detect 视频.mp4 --conf 0.5  # 调整置信度阈值
  结果保存到 results/ 文件夹。

  ## 模型来源
  阶段一用 ultralytics 训练 yolo11s（验证集 mAP50=0.992），导出为 best.onnx。
  类别顺序：blue3, blue1, bluesb, red3, red1, redsb。

  ## 已知问题
  - 极小/极远装甲板可能漏检（目标检测常见边界情况）
  - 装甲板上的数字可能被灯条法误检，已用"左右边缘配对"缓解
  - 虚拟机内摄像头需要 USB 直通才能使用
  - 需要先抠图画点再画绿框
