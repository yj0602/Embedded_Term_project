"""Member B image adapter. Does not command joints, gripper, IK or policy."""
import argparse
import json
import sys
import time
from pathlib import Path

from .messages import Freshness, make_record
from .vision import Camera, Detector, DEFAULT_SETTINGS, overlay
from .homography_camera import HomographyCamera


def main():
    # Keep ROS imports out of the geometry/unit-test dependency graph.
    import rclpy
    from rclpy.node import Node
    from rclpy.clock import Clock, ClockType
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.utilities import remove_ros_args
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from cv_bridge import CvBridge

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', help='existing Week 7 checkpoint; omit for HSV fallback')
    p.add_argument('--backend', choices=('auto', 'yolo', 'hsv'))
    p.add_argument('--calibration', required=True)
    p.add_argument('--experimental-homography', action='store_true')
    p.add_argument('--settings', default=str(DEFAULT_SETTINGS))
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-age-s', type=float, default=.5)
    p.add_argument('--future-tolerance-s', type=float, default=.05)
    a = p.parse_args(remove_ros_args(args=sys.argv)[1:])
    cam = (HomographyCamera(a.calibration)
           if a.experimental_homography
           else Camera.load(a.calibration))
    settings = json.loads(Path(a.settings).read_text(encoding='utf-8'))
    detector = Detector(a.model, cam, settings, a.device, a.backend)
    print(f'perception backend: {detector.backend}')

    class VisionNode(Node):
        def __init__(self):
            super().__init__('team7_vision')
            self.declare_parameter('plane_valid', settings.get('plane_valid') is True)
            self.freshness = Freshness(a.max_age_s, a.future_tolerance_s)
            self.bridge = CvBridge()
            image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                   durability=DurabilityPolicy.VOLATILE)
            self.pub = self.create_publisher(String, '/pickplace/cube', 1)
            self.debug = self.create_publisher(Image, '/pickplace/debug_image', image_qos)
            self.create_subscription(Image, '/top_cam', self.on_image, image_qos)
            # Wall-clock watchdog also works when simulation /clock pauses.
            self.watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)
            self.create_timer(min(.1, a.max_age_s / 2), self.watchdog, clock=self.watchdog_clock)

        def now_s(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def publish(self, stamp, detection=None):
            self.pub.publish(String(data=json.dumps(make_record(stamp, detection), allow_nan=False)))

        def watchdog(self):
            if self.freshness.expired(time.monotonic()) or not self.get_parameter('plane_valid').value:
                self.publish(self.freshness.last_stamp if self.freshness.last_stamp is not None else 0.)

        def on_image(self, msg):
            stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            reason = self.freshness.check(stamp, self.now_s(), time.monotonic())
            if reason:
                self.get_logger().warning(reason)
                self.publish(max(0., stamp))
                return
            detection, frame = None, None
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                if self.get_parameter('plane_valid').value:
                    detection = detector.detect(frame)
                # Reject results which became stale while inference was running.
                if self.now_s() - stamp > a.max_age_s or self.now_s() < stamp - a.future_tolerance_s:
                    detection = None
                self.publish(stamp, detection)
            except Exception as exc:
                self.get_logger().error(str(exc))
                self.publish(stamp)
            # Debug failure must neither suppress the pose nor change its validity.
            if frame is not None:
                try:
                    im = self.bridge.cv2_to_imgmsg(overlay(frame, detection, cam), 'bgr8')
                    im.header = msg.header
                    self.debug.publish(im)
                except Exception as exc:
                    self.get_logger().warning('debug image: ' + str(exc))

    rclpy.init(args=sys.argv)
    node = None
    try:
        node = VisionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
