"""Namespaced ROS 2 coordinate frames and localization diagnostics."""
from math import cos, sin
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from .survey import compose, relative


def transform(stamp, parent, child, pose):
    t = TransformStamped(child_frame_id=child)
    t.header.stamp, t.header.frame_id = stamp, parent
    t.transform.translation.x = float(pose[0])
    t.transform.translation.y = float(pose[1])
    t.transform.rotation.z, t.transform.rotation.w = sin(pose[2]/2), cos(pose[2]/2)
    return t


class Outputs:
    def __init__(self, node):
        self.tf = node.create_publisher(TFMessage,'tf',5)
        self.health = node.create_publisher(DiagnosticArray,'localization/diagnostics',5)

    def publish(self, state, estimator):
        odom = estimator.ekf.state[:3]
        offset = compose((state.x,state.y,state.yaw),relative(odom,(0.,0.,0.)))
        self.tf.publish(TFMessage(transforms=[
            transform(state.stamp,'map','odom',offset),
            transform(state.stamp,'odom','rear_axle',odom)]))
        if state.tick != estimator.last_scan:
            return
        slip = estimator.ekf.slip
        reading = DiagnosticStatus(name='rear_axle/localization', hardware_id='roof',
                                   level=DiagnosticStatus.WARN if slip.active else DiagnosticStatus.OK,
                                   message='Wheel slip' if slip.active else 'Tracking')
        metrics = dict(backend=estimator.mode, inliers=estimator.inliers, residual_m=estimator.rmse,
                       slip_mps=slip.innovation, slipping=slip.active, slip_events=slip.events,
                       recoveries=estimator.recoveries)
        reading.values = [KeyValue(key=k,value=str(v)) for k,v in metrics.items()]
        msg = DiagnosticArray(status=[reading])
        msg.header.stamp = state.stamp
        self.health.publish(msg)
