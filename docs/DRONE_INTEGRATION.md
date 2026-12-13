# LeafGuard AI — Drona Aviation Drone Integration Contract

**Status:** Hardware-independent integration boundary (`P0/P1` complete; live physical drone camera integration pending `P2` client discovery).  
**Important:** LeafGuard AI performs **visual crop-health screening only**. It never issues flight control, navigation, or spraying commands.

## 1. Reference Drona Aviation Resources
- `https://github.com/DronaAviation/plutocontrol`
- `https://github.com/DronaAviation/pluto_cam_ros2`
- `https://github.com/DronaAviation/Resources`
- `https://dronaaviation.com/python`

## 2. `FrameSource` Adapter Contract (`leafguard_sdk/framesource.py`)
Any future Drona camera stream adapter must implement `leafguard_sdk.FrameSource`:
- Yield `FramePacket` instances with **explicit RGB `PIL.Image`** (convert BGR/YUV420/MJPEG to RGB inside the adapter).
- Provide monotonic `frame_id` and `timestamp_s`.
- Enforce bounded latest-frame queue (`maxlen=2`) and drop stale frames rather than buffering unboundedly.
- Implement `close()` for graceful stream shutdown and bounded exponential backoff on disconnect.
- Validate any network endpoint with `validate_network_camera_url(url, allowlisted_hosts=...)` to prevent SSRF.

## 3. Client Discovery Checklist (Required Before P2 Field Deployment)
1. Exact drone model, camera module, sensor resolution, lens FOV, and operating altitude (meters).
2. Video protocol & transport (e.g., RTSP, UDP/H.264, ROS2 `sensor_msgs/Image`, or Python SDK callback).
3. Target crops, diseases, and minimum lesion pixel size at working altitude.
4. Onboard vs ground-station compute hardware, thermal limits, and offline/network constraints.
5. Client data rights, consent for field footage collection, and target false-positive/false-negative acceptance criteria.
