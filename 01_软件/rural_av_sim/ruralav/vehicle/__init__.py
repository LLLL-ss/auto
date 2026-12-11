"""实验车 / 模拟车的 AT 指令输出。默认关闭：不连接、不开启自动输出时，软件仍只做录像离线分析。

  protocol     指令编码与取值范围
  controller   换挡时序、油门与转向限幅、看门狗（不含网络）
  mapping      逐帧分析结果 → 行驶方式与转向数值
  transport    UDP / TCP 直连、yunweb 中继、演练
  link         后台收发线程与记录
  simulator    联调用的协议模拟车辆
"""
