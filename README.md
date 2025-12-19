# MediaPipe Hand 手势识别：响指打开微信

这是一个使用 Python + MediaPipe 的手势识别小项目，通过摄像头识别手势：
- 响指：拇指与中指快速靠近再张开，触发打开桌面微信
- 比耶、点赞、张开手掌：在控制台输出中文日志

## 环境要求

- Windows
- Python 3.9+（已在 3.13 上验证）
- 摄像头

## 安装依赖

```powershell
pip install mediapipe opencv-python pillow
```

## 下载模型

将模型保存为 `hand_landmarker.task` 到项目目录：

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "D:\PythonProject\MediaPipeHand\hand_landmarker.task"
```

或者设置环境变量指定模型路径：

```powershell
$env:HAND_LANDMARKER_TASK="C:\path\to\hand_landmarker.task"
```

## 微信路径

如果微信不是默认安装路径，需要设置环境变量：

```powershell
$env:WECHAT_EXE="C:\Program Files (x86)\Tencent\WeChat\WeChat.exe"
```

## 运行

```powershell
python D:\PythonProject\MediaPipeHand\snap_to_wechat.py
```

按 `Esc` 退出。

## 可调参数

在 `snap_to_wechat.py` 中可以调节：

- `close_thresh`：拇指中指“靠近”阈值
- `open_thresh`：拇指中指“张开”阈值
- `snap_window_s`：从靠近到张开的时间窗口
- `cooldown_s`：触发微信后的冷却时间
- `gesture_cooldown_s`：手势日志输出冷却时间

建议做响指时观察窗口中的 `距离` 数值，再根据实际情况微调阈值。
