# Modified by ROKAE Robotics in 2026.

"""
Provides the OrbbecCamera class for capturing frames from Orbbec depth cameras
(e.g., Femto Bolt, Femto Mega, Astra series).
"""

import logging
import time
from threading import Event, Lock, Thread
from typing import Any

import cv2  # type: ignore
import numpy as np
from numpy.typing import NDArray

try:
    import pyorbbecsdk as ob  # type: ignore
except Exception as e:
    logging.info(f"Could not import pyorbbecsdk: {e}")
    ob = None  # type: ignore[assignment]

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..camera import Camera
from ..configs import ColorMode
from ..utils import get_cv2_rotation
from .configuration_orbbec import OrbbecCameraConfig

logger = logging.getLogger(__name__)

# Mapping from Orbbec OBFormat to OpenCV decode flags / numpy dtypes
_OB_FORMAT_TO_STR = {
    # These are resolved at runtime to avoid NameError when pyorbbecsdk is not installed
}


def _get_ob_formats() -> dict:
    """Returns a mapping of OBFormat enum values to descriptive strings."""
    try:
        return {
            ob.OBFormat.RGB: "RGB",
            ob.OBFormat.BGR: "BGR",
            ob.OBFormat.MJPG: "MJPG",
            ob.OBFormat.YUYV: "YUYV",
            ob.OBFormat.Z16: "Z16",
        }
    except Exception:
        return {}


class OrbbecCamera(Camera):
    """
    Manages interactions with Orbbec depth cameras for frame and depth recording.

    This class provides an interface similar to `RealSenseCamera` but uses the
    `pyorbbecsdk` library. It supports device identification by serial number or
    device index, and can capture both color and depth streams.

    Use the provided utility script to find available camera indices and default profiles:
    ```bash
    lerobot-find-cameras orbbec
    ```

    An `OrbbecCamera` instance requires a configuration object specifying the
    camera's serial number or numeric device index. If using the index, ensure
    only one camera is connected or specify the correct index.

    Example:
        ```python
        from lerobot.cameras.orbbec import OrbbecCamera, OrbbecCameraConfig
        from lerobot.cameras import ColorMode, Cv2Rotation

        # Basic usage with serial number
        config = OrbbecCameraConfig(serial_number_or_index="AY3Z331001Y", fps=30, width=640, height=480)
        camera = OrbbecCamera(config)
        camera.connect()

        # Read 1 frame synchronously
        color_image = camera.read()
        print(color_image.shape)

        # Read 1 frame asynchronously
        async_image = camera.async_read()

        # When done, properly disconnect the camera
        camera.disconnect()

        # Example with depth capture
        config_depth = OrbbecCameraConfig(
            serial_number_or_index="AY3Z331001Y",
            fps=30, width=640, height=480,
            use_depth=True,
        )
        depth_camera = OrbbecCamera(config_depth)
        depth_camera.connect()
        depth_map = depth_camera.read_depth()
        depth_camera.disconnect()
        ```
    """

    def __init__(self, config: OrbbecCameraConfig):
        """
        Initializes the OrbbecCamera instance.

        Args:
            config: The configuration settings for the camera.
        """
        super().__init__(config)

        self.config = config
        self.serial_number_or_index = config.serial_number_or_index
        self.color_mode = config.color_mode
        self.use_depth = config.use_depth
        self.warmup_s = config.warmup_s

        self.ob_pipeline: "ob.Pipeline | None" = None

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_frame: NDArray[Any] | None = None
        self.new_frame_event: Event = Event()

        self.rotation: int | None = get_cv2_rotation(config.rotation)

        if self.height and self.width:
            self.capture_width, self.capture_height = self.width, self.height
            if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                self.capture_width, self.capture_height = self.height, self.width
        else:
            self.capture_width = None
            self.capture_height = None

        # Actual depth stream dimensions (may differ from color stream dimensions)
        self.depth_capture_width: int | None = None
        self.depth_capture_height: int | None = None

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.serial_number_or_index})"

    @property
    def is_connected(self) -> bool:
        """Checks if the camera pipeline is running."""
        return self.ob_pipeline is not None

    def _get_device(self) -> "ob.Device":
        """Returns the Orbbec device specified by serial number or index."""
        if ob is None:
            raise ImportError(
                "pyorbbecsdk is not installed (import failed; `ob` is undefined). "
                "Install with: pip install pyorbbecsdk2 "
                "(see lerobot/cameras/orbbec/README.md or Orbbec official docs)."
            )
        ctx = ob.Context()
        ctx.set_logger_level(ob.OBLogLevel.NONE)
        device_list = ctx.query_devices()
        count = device_list.get_count()

        if count == 0:
            raise ConnectionError(
                f"No Orbbec devices detected. "
                "Run `lerobot-find-cameras orbbec` to verify device connectivity."
            )

        # Try numeric index first
        if self.serial_number_or_index.isdigit():
            idx = int(self.serial_number_or_index)
            if idx >= count:
                raise ValueError(
                    f"Device index {idx} out of range. Only {count} Orbbec device(s) connected."
                )
            return device_list.get_device_by_index(idx)

        # Otherwise search by serial number
        for i in range(count):
            device = device_list.get_device_by_index(i)
            sn = device.get_device_info().get_serial_number()
            if sn == self.serial_number_or_index:
                return device

        available_sns = [
            device_list.get_device_by_index(i).get_device_info().get_serial_number()
            for i in range(count)
        ]
        raise ValueError(
            f"No Orbbec device found with serial number '{self.serial_number_or_index}'. "
            f"Available serial numbers: {available_sns}"
        )

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """
        Detects available Orbbec cameras connected to the system.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries where each entry contains
            device info ('type', 'id', 'name', 'firmware_version') and
            default stream profile properties ('width', 'height', 'fps', 'format').

        Raises:
            OSError: If pyorbbecsdk is not installed.
        """
        try:
            ctx = ob.Context()
            ctx.set_logger_level(ob.OBLogLevel.NONE)
        except Exception as exc:
            raise OSError(
                "pyorbbecsdk is not installed. "
                "Please install it to use Orbbec cameras."
            ) from exc

        found_cameras_info = []
        device_list = ctx.query_devices()
        count = device_list.get_count()

        for i in range(count):
            try:
                device = device_list.get_device_by_index(i)
                info = device.get_device_info()

                camera_info: dict[str, Any] = {
                    "type": "Orbbec",
                    "index": i,
                    "id": info.get_serial_number(),
                    "name": info.get_name(),
                    "firmware_version": info.get_firmware_version(),
                }

                # Get default color stream profile
                try:
                    pipeline = ob.Pipeline(device)
                    profile_list = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
                    default_profile = profile_list.get_default_video_stream_profile()
                    camera_info["default_stream_profile"] = {
                        "stream_type": "Color",
                        "format": str(default_profile.get_format()),
                        "width": default_profile.get_width(),
                        "height": default_profile.get_height(),
                        "fps": default_profile.get_fps(),
                    }
                except Exception as e:
                    logger.debug(f"Could not get default color profile for device {i}: {e}")

                found_cameras_info.append(camera_info)

            except Exception as e:
                logger.warning(f"Could not query Orbbec device at index {i}: {e}")

        return found_cameras_info

    def connect(self, warmup: bool = True) -> None:
        """
        Connects to the Orbbec camera and starts the pipeline.

        Initializes the Orbbec pipeline, configures the required streams (color
        and optionally depth), starts the pipeline, and validates the actual stream settings.

        Raises:
            DeviceAlreadyConnectedError: If the camera is already connected.
            ConnectionError: If no Orbbec devices are detected or the pipeline fails to start.
            ValueError: If the device index/serial number is invalid.
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        device = self._get_device()
        pipeline = ob.Pipeline(device)
        config = ob.Config()

        # Configure color stream
        try:
            color_profile_list = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
            if self.capture_width and self.capture_height and self.fps:
                # Try to find an RGB format first, then fall back to MJPG
                color_profile = None
                for fmt in (ob.OBFormat.RGB, ob.OBFormat.MJPG, ob.OBFormat.BGR, ob.OBFormat.YUYV):
                    try:
                        color_profile = color_profile_list.get_video_stream_profile(
                            self.capture_width, self.capture_height, fmt, self.fps
                        )
                        break
                    except Exception:
                        continue
                if color_profile is None:
                    color_profile = color_profile_list.get_default_video_stream_profile()
                    logger.warning(
                        f"{self}: Requested color profile ({self.capture_width}x{self.capture_height}"
                        f"@{self.fps}) not found. Using default: "
                        f"{color_profile.get_width()}x{color_profile.get_height()}@{color_profile.get_fps()}"
                    )
            else:
                color_profile = color_profile_list.get_default_video_stream_profile()

            config.enable_stream(color_profile)

        except Exception as e:
            raise ConnectionError(f"{self}: Failed to configure color stream: {e}") from e

        # Configure depth stream (optional)
        if self.use_depth:
            try:
                depth_profile_list = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                if self.capture_width and self.capture_height and self.fps:
                    try:
                        depth_profile = depth_profile_list.get_video_stream_profile(
                            self.capture_width, self.capture_height, ob.OBFormat.Z16, self.fps
                        )
                    except Exception:
                        depth_profile = depth_profile_list.get_default_video_stream_profile()
                        logger.warning(
                            f"{self}: Requested depth profile not found. Using default: "
                            f"{depth_profile.get_width()}x{depth_profile.get_height()}"
                            f"@{depth_profile.get_fps()}"
                        )
                else:
                    depth_profile = depth_profile_list.get_default_video_stream_profile()

                config.enable_stream(depth_profile)
                self.depth_capture_width = depth_profile.get_width()
                self.depth_capture_height = depth_profile.get_height()

            except Exception as e:
                raise ConnectionError(f"{self}: Failed to configure depth stream: {e}") from e

        try:
            pipeline.start(config)
        except Exception as e:
            raise ConnectionError(
                f"{self}: Failed to start Orbbec pipeline. "
                "Run `lerobot-find-cameras orbbec` to find available cameras."
            ) from e

        self.ob_pipeline = pipeline
        self._configure_capture_settings()

        if warmup:
            start_time = time.time()
            while time.time() - start_time < self.warmup_s:
                try:
                    self.read()
                except Exception:
                    pass
                time.sleep(0.1)

        logger.info(f"{self} connected.")

    def _configure_capture_settings(self) -> None:
        """Updates fps/width/height from the actual pipeline stream profile if not already set."""
        if not self.is_connected or self.ob_pipeline is None:
            raise DeviceNotConnectedError(f"Cannot configure settings for {self}: not connected.")

        # Query the active color stream profile from the pipeline
        try:
            active_profile_list = self.ob_pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
            stream = active_profile_list.get_default_video_stream_profile()

            if self.fps is None:
                self.fps = stream.get_fps()

            if self.width is None or self.height is None:
                actual_width = stream.get_width()
                actual_height = stream.get_height()
                if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                    self.width, self.height = actual_height, actual_width
                    self.capture_width, self.capture_height = actual_width, actual_height
                else:
                    self.width, self.height = actual_width, actual_height
                    self.capture_width, self.capture_height = actual_width, actual_height

        except Exception as e:
            logger.debug(f"{self}: Could not read active profile from pipeline: {e}")

    def _decode_color_frame(self, color_frame: "ob.ColorFrame") -> NDArray[Any]:
        """
        Decodes a raw Orbbec ColorFrame to a numpy RGB array.

        Handles RGB, BGR, MJPG, and YUYV formats.

        Args:
            color_frame: The raw Orbbec ColorFrame object.

        Returns:
            np.ndarray: Decoded image in RGB format (H, W, 3) as uint8.
        """
        fmt = color_frame.get_format()
        width = color_frame.get_width()
        height = color_frame.get_height()
        raw = np.asanyarray(color_frame.get_data(), dtype=np.uint8)

        if fmt == ob.OBFormat.RGB:
            image = raw.reshape((height, width, 3))
            # Already RGB
        elif fmt == ob.OBFormat.BGR:
            image = raw.reshape((height, width, 3))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif fmt == ob.OBFormat.MJPG:
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)  # Returns BGR
            if image is None:
                raise RuntimeError(f"{self}: Failed to decode MJPG color frame.")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif fmt == ob.OBFormat.YUYV:
            image = raw.reshape((height, width, 2))
            image = cv2.cvtColor(image, cv2.COLOR_YUV2RGB_YUYV)
        else:
            # Generic attempt: try decoding as JPEG first, then reshape as RGB
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                raise RuntimeError(
                    f"{self}: Unsupported color frame format: {fmt}. "
                    "Please configure the camera to use RGB, BGR, MJPG, or YUYV."
                )

        return image

    def read(self, color_mode: ColorMode | None = None, timeout_ms: int = 2000) -> NDArray[Any]:
        """
        Reads a single color frame synchronously from the camera.

        Args:
            color_mode: Override the output color mode (RGB or BGR).
                        If None, uses the instance's default `self.color_mode`.
            timeout_ms: Maximum time in milliseconds to wait for a frame. Defaults to 2000ms.

        Returns:
            np.ndarray: The captured color frame (H, W, 3) as uint8, in the configured color mode.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If reading frames from the pipeline fails.
            ValueError: If an invalid `color_mode` is requested.
        """
        if not self.is_connected or self.ob_pipeline is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if color_mode is not None and color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"Invalid requested color mode '{color_mode}'. Expected {ColorMode.RGB} or {ColorMode.BGR}."
            )

        start_time = time.perf_counter()

        frameset = self.ob_pipeline.wait_for_frames(timeout_ms)
        if frameset is None:
            raise RuntimeError(f"{self} read failed: no frameset received within {timeout_ms}ms.")

        color_frame = frameset.get_color_frame()
        if color_frame is None:
            raise RuntimeError(f"{self} read failed: color frame is None.")

        # Decode to RGB
        color_image = self._decode_color_frame(color_frame)
        color_image_processed = self._postprocess_image(color_image, color_mode)

        read_duration_ms = (time.perf_counter() - start_time) * 1e3
        logger.debug(f"{self} read took: {read_duration_ms:.1f}ms")

        return color_image_processed

    def read_depth(self, timeout_ms: int = 2000) -> NDArray[Any]:
        """
        Reads a single depth frame synchronously from the camera.

        Args:
            timeout_ms: Maximum time in milliseconds to wait for a frame. Defaults to 2000ms.

        Returns:
            np.ndarray: Depth map (H, W) as uint16, values in millimeters, with rotation applied.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If depth is not enabled or reading frames fails.
        """
        if not self.is_connected or self.ob_pipeline is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if not self.use_depth:
            raise RuntimeError(
                f"Failed to capture depth frame: depth stream is not enabled for {self}. "
                "Set `use_depth=True` in the configuration."
            )

        start_time = time.perf_counter()

        frameset = self.ob_pipeline.wait_for_frames(timeout_ms)
        if frameset is None:
            raise RuntimeError(f"{self} read_depth failed: no frameset received within {timeout_ms}ms.")

        depth_frame = frameset.get_depth_frame()
        if depth_frame is None:
            raise RuntimeError(f"{self} read_depth failed: depth frame is None.")

        width = depth_frame.get_width()
        height = depth_frame.get_height()
        raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_map = raw.reshape((height, width))

        depth_map_processed = self._postprocess_image(depth_map, depth_frame=True)

        read_duration_ms = (time.perf_counter() - start_time) * 1e3
        logger.debug(f"{self} read_depth took: {read_duration_ms:.1f}ms")

        return depth_map_processed

    def _postprocess_image(
        self,
        image: NDArray[Any],
        color_mode: ColorMode | None = None,
        depth_frame: bool = False,
    ) -> NDArray[Any]:
        """
        Applies color conversion and rotation to a decoded frame.

        For color frames, the input is expected to be in RGB format.
        For depth frames, the input is a 2D uint16 array.

        Args:
            image: The decoded image (RGB for color, uint16 2D for depth).
            color_mode: Target color mode. If None, uses `self.color_mode`.
            depth_frame: Whether the image is a depth frame (2D).

        Returns:
            np.ndarray: The processed image with color conversion and rotation applied.
        """
        if color_mode is not None and color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"Invalid requested color mode '{color_mode}'. Expected {ColorMode.RGB} or {ColorMode.BGR}."
            )

        if depth_frame:
            h, w = image.shape
        else:
            h, w, c = image.shape
            if c != 3:
                raise RuntimeError(
                    f"{self} frame channels={c} does not match expected 3 channels (RGB)."
                )

        if depth_frame:
            expected_w = self.depth_capture_width
            expected_h = self.depth_capture_height
        else:
            expected_w = self.capture_width
            expected_h = self.capture_height

        if expected_h is not None and expected_w is not None:
            if h != expected_h or w != expected_w:
                raise RuntimeError(
                    f"{self} frame size ({w}x{h}) does not match configured "
                    f"capture size ({expected_w}x{expected_h})."
                )

        processed_image = image

        if not depth_frame:
            effective_mode = color_mode if color_mode is not None else self.color_mode
            if effective_mode == ColorMode.BGR:
                processed_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]:
            processed_image = cv2.rotate(processed_image, self.rotation)

        return processed_image

    def _read_loop(self) -> None:
        """Internal loop run by the background thread for asynchronous reading."""
        if self.stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")

        while not self.stop_event.is_set():
            try:
                color_image = self.read(timeout_ms=1000)
                with self.frame_lock:
                    self.latest_frame = color_image
                self.new_frame_event.set()

            except DeviceNotConnectedError:
                break
            except Exception as e:
                logger.warning(f"Error reading frame in background thread for {self}: {e}")

    def _start_read_thread(self) -> None:
        """Starts or restarts the background read thread."""
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.1)
        if self.stop_event is not None:
            self.stop_event.set()

        self.stop_event = Event()
        self.thread = Thread(target=self._read_loop, args=(), name=f"{self}_read_loop")
        self.thread.daemon = True
        self.thread.start()

    def _stop_read_thread(self) -> None:
        """Signals the background read thread to stop and waits for it to join."""
        if self.stop_event is not None:
            self.stop_event.set()

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        self.thread = None
        self.stop_event = None

    def async_read(self, timeout_ms: float = 2000) -> NDArray[Any]:
        """
        Reads the latest available color frame asynchronously via background thread.

        Retrieves the most recent color frame from the background read thread.
        Does not block on the camera hardware directly.

        Args:
            timeout_ms: Maximum time in milliseconds to wait for a frame. Defaults to 2000ms.

        Returns:
            np.ndarray: The latest captured color frame (H, W, 3) as uint8.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            TimeoutError: If no frame becomes available within the specified timeout.
            RuntimeError: If the background thread died unexpectedly.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.thread is None or not self.thread.is_alive():
            self._start_read_thread()

        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            thread_alive = self.thread is not None and self.thread.is_alive()
            raise TimeoutError(
                f"Timed out waiting for frame from {self} after {timeout_ms}ms. "
                f"Read thread alive: {thread_alive}."
            )

        with self.frame_lock:
            frame = self.latest_frame
            self.new_frame_event.clear()

        if frame is None:
            raise RuntimeError(f"Internal error: Event set but no frame available for {self}.")

        return frame

    def disconnect(self) -> None:
        """
        Disconnects from the camera, stops the pipeline, and releases resources.

        Stops the background read thread (if running) and stops the Orbbec pipeline.

        Raises:
            DeviceNotConnectedError: If the camera is already disconnected.
        """
        if not self.is_connected and self.thread is None:
            raise DeviceNotConnectedError(
                f"Attempted to disconnect {self}, but it appears already disconnected."
            )

        if self.thread is not None:
            self._stop_read_thread()

        if self.ob_pipeline is not None:
            try:
                self.ob_pipeline.stop()
            except Exception as e:
                logger.warning(f"{self}: Error stopping pipeline: {e}")
            self.ob_pipeline = None

        logger.info(f"{self} disconnected.")
