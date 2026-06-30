# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# Modified by ROKAE Robotics in 2026.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass

from ..configs import CameraConfig, ColorMode, Cv2Rotation


@CameraConfig.register_subclass("orbbec")
@dataclass
class OrbbecCameraConfig(CameraConfig):
    """Configuration class for Orbbec cameras (e.g., Femto Bolt, Femto Mega, Astra series).

    This class provides specialized configuration options for Orbbec cameras,
    including support for depth sensing and device identification via serial number or index.

    Example configurations:
    ```python
    # Basic configurations
    OrbbecCameraConfig(serial_number_or_index="AY3Z331001Y", fps=30, width=1280, height=720)
    OrbbecCameraConfig(serial_number_or_index="AY3Z331001Y", fps=30, width=640, height=480)

    # Use first detected device by index
    OrbbecCameraConfig(serial_number_or_index="0", fps=30, width=640, height=480)

    # Advanced configurations
    OrbbecCameraConfig(serial_number_or_index="AY3Z331001Y", fps=30, width=640, height=480, use_depth=True)
    OrbbecCameraConfig(serial_number_or_index="AY3Z331001Y", fps=30, width=640, height=480,
                       rotation=Cv2Rotation.ROTATE_90)
    ```

    Attributes:
        serial_number_or_index: Unique serial number string (e.g. "AY3Z331001Y") or
            a numeric string index (e.g. "0") to identify the camera device.
        fps: Requested frames per second for the color stream.
        width: Requested frame width in pixels for the color stream.
        height: Requested frame height in pixels for the color stream.
        color_mode: Color mode for image output (RGB or BGR). Defaults to RGB.
        use_depth: Whether to enable depth stream. Defaults to False.
        rotation: Image rotation setting (0°, 90°, 180°, or 270°). Defaults to no rotation.
        warmup_s: Time reading frames before returning from connect (in seconds).

    Note:
        - Depth stream configuration (if enabled) will use the same FPS as the color stream.
        - The actual resolution and FPS may be adjusted to the nearest supported mode.
        - For `fps`, `width` and `height`, either all of them need to be set, or none of them.
    """

    serial_number_or_index: str = "0"
    color_mode: ColorMode = ColorMode.RGB
    use_depth: bool = False
    rotation: Cv2Rotation = Cv2Rotation.NO_ROTATION
    warmup_s: int = 1

    def __post_init__(self) -> None:
        if self.color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"`color_mode` is expected to be {ColorMode.RGB.value} or {ColorMode.BGR.value}, "
                f"but {self.color_mode} is provided."
            )

        if self.rotation not in (
            Cv2Rotation.NO_ROTATION,
            Cv2Rotation.ROTATE_90,
            Cv2Rotation.ROTATE_180,
            Cv2Rotation.ROTATE_270,
        ):
            raise ValueError(
                f"`rotation` is expected to be in "
                f"{(Cv2Rotation.NO_ROTATION, Cv2Rotation.ROTATE_90, Cv2Rotation.ROTATE_180, Cv2Rotation.ROTATE_270)}, "
                f"but {self.rotation} is provided."
            )

        values = (self.fps, self.width, self.height)
        if any(v is not None for v in values) and any(v is None for v in values):
            raise ValueError(
                f"`fps`, `width` and `height` must all be set or all be None, "
                f"but got fps={self.fps}, width={self.width}, height={self.height}."
            )
