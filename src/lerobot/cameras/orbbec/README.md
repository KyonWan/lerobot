<!-- Modified by ROKAE Robotics in 2026. -->

# Orbbec 相机

目前测试使用的相机型号：**Orbbec Gemini 2** 和 **Orbbec Gemini 336L**。

## 分辨率说明

lerobot 默认要求彩色流与深度流的分辨率和帧率保持一致，但 Orbbec Gemini 2 相机的原生支持规格如下：

| 流类型 | 分辨率 @ 帧率 |
|--------|--------------|
| 彩色（Color） | 1920 × 1080 @ 30fps，1280 × 720 @ 60fps |
| 深度（Depth） | 1280 × 800 @ 30fps，640 × 400 @ 60fps |

> **注意**：配置以彩色流为主，深度流会自动回退到最接近的支持分辨率。例如配置彩色流为 1280 × 720 @ 30fps 时，深度流将回退到 1280 × 800 @ 30fps。

---

## 安装依赖
```
pip install pyorbbecsdk2
```

## 查找相机

使用以下命令列出当前连接的 Orbbec 设备及其默认流配置：

```bash
lerobot-find-cameras orbbec
```

示例输出：

```
--- Detected Cameras ---
Camera #0:
  Type: Orbbec
  Index: 0
  Id: CPCBC53000JE
  Name: Orbbec Gemini 336L
  Firmware version: 1.4.60
  Default stream profile:
    Stream_type: Color
    Format: OBFormat.MJPG
    Width: 1280
    Height: 720
    Fps: 30
--------------------
Camera #1:
  Type: Orbbec
  Index: 1
  Id: AY3Z331001Y
  Name: Orbbec Gemini 2
  Firmware version: 1.4.98
  Default stream profile:
    Stream_type: Color
    Format: OBFormat.MJPG
    Width: 1280
    Height: 720
    Fps: 30
--------------------
```

---

## 简单使用

```python
from PIL import Image
from lerobot.cameras.orbbec import OrbbecCamera, OrbbecCameraConfig

config = OrbbecCameraConfig(
    serial_number_or_index="CPCBC53000JE",  # 序列号，或用 "0" / "1" 指定设备索引
    fps=30,
    width=1280,
    height=720,
    use_depth=False,
)
camera = OrbbecCamera(config)
camera.connect()

color_img = camera.read()           # 返回 RGB uint8 numpy 数组
Image.fromarray(color_img).save("color.png")

camera.disconnect()
```

### 同时读取彩色 + 深度

```python
from PIL import Image
from lerobot.cameras.orbbec import OrbbecCamera, OrbbecCameraConfig

config = OrbbecCameraConfig(
    serial_number_or_index="0",     # 使用第一个检测到的设备
    fps=30,
    width=1280,
    height=800,
    use_depth=True,
)
camera = OrbbecCamera(config)
camera.connect()

color_img = camera.read()           # RGB uint8, shape (H, W, 3)
Image.fromarray(color_img).save("color.png")

depth_map = camera.read_depth()     # uint16 深度图（单位：mm），shape (H, W)
Image.fromarray(depth_map).save("depth.png")

camera.disconnect()
```

---

## 配置参数说明

`OrbbecCameraConfig` 支持以下参数：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `serial_number_or_index` | `str` | `"0"` | 设备序列号（如 `"AY3Z331001Y"`）或设备索引字符串（如 `"0"`） |
| `fps` | `int \| None` | `None` | 彩色流帧率，需与 `width`/`height` 同时设置或同时为 `None` |
| `width` | `int \| None` | `None` | 彩色流宽度（像素） |
| `height` | `int \| None` | `None` | 彩色流高度（像素） |
| `color_mode` | `ColorMode` | `RGB` | 图像颜色通道顺序，支持 `RGB` 或 `BGR` |
| `use_depth` | `bool` | `False` | 是否同时启用深度流 |
| `rotation` | `Cv2Rotation` | `NO_ROTATION` | 图像旋转角度：`NO_ROTATION` / `ROTATE_90` / `ROTATE_180` / `ROTATE_270` |
| `warmup_s` | `int` | `1` | `connect()` 时预热读帧的秒数 |

---

## 在 lerobot 录制脚本中配置

在 `CAMERAS_CONFIG` 环境变量中以 `type: orbbec` 指定 Orbbec 相机，可与其他相机类型（如 `intelrealsense`）混合使用：

```bash
CAMERAS_CONFIG="{
  external: {type: intelrealsense, serial_number_or_name: '125322064245', width: 640, height: 480, fps: 60, use_depth: false},
  wrist:    {type: intelrealsense, serial_number_or_name: '125322062165', width: 640, height: 480, fps: 60, use_depth: false},
  tmp:      {type: orbbec, serial_number_or_index: 0, width: 640, height: 480, fps: 60, use_depth: false}
}"
```

> `serial_number_or_index` 可填设备序列号字符串（如 `'AY3Z331001Y'`）或整数索引（如 `0`）。
