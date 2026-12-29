"""Wire decoding for the additional, time-resolved ROS lidar."""
import base64
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

POINT = np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('intensity','<f4'),
                  ('time','<f4'),('ring','<u2'),('pad','<u2')])


def cloud_message(payload):
    raw = np.frombuffer(base64.b64decode(payload, validate=True), '<f4').reshape(-1,6)
    if (not len(raw) or not np.isfinite(raw).all() or (raw[:,4] < 0).any() or
            (raw[:,4] >= 12).any() or not np.equal(raw[:,4], np.floor(raw[:,4])).all() or
            np.any(np.diff(raw[:,3]) < 0) or raw[0,3]<0 or not .085<=raw[-1,3]<=.10000001):
        raise RuntimeError('Invalid spinning lidar packet')
    data = np.zeros(len(raw), dtype=POINT)
    for i,k in enumerate(('x','y','z','time','ring','intensity')):
        data[k] = raw[:,i]
    fields = [PointField(name=k,offset=POINT.fields[k][1],count=1,
                         datatype=PointField.UINT16 if k=='ring' else PointField.FLOAT32)
              for k in POINT.names[:-1]]
    return PointCloud2(height=1,width=len(data),fields=fields,is_dense=True,
                       point_step=POINT.itemsize,row_step=data.nbytes,data=data.tobytes())
