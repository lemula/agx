"""Global acquisition from perpendicular wall directions and surveyed landmarks."""
from math import pi
import numpy as np

from .survey import horizontal, rotate


def _peak(values):
    # Fit the dominant narrow mode without assuming the robot is near the origin.
    hist, edges = np.histogram(values, bins=2400, range=(-120.,120.))
    i = int(np.argmax(np.convolve(hist, np.ones(3), 'same')))
    subset = values[np.abs(values-edges[i]-.05)<.15]
    if len(subset)<35:
        raise RuntimeError('Missing independent wall direction')
    return float(np.median(subset))


def acquire(survey, scan, reflectors):
    """Resolve the rectangle's four yaw hypotheses; reject ambiguous evidence."""
    p = horizontal(scan)
    if len(p) < 150:
        raise RuntimeError('Sparse scan for global recovery')
    # Longer chords reduce angular noise. Reject large jumps and short chords.
    d = np.roll(p, -8, axis=0)-p
    length = np.linalg.norm(d, axis=1)
    d = d[(length>.45)&(length<8.)]
    angle = np.arctan2(d[:,1],d[:,0])
    heading = -np.angle(np.exp(4j*angle).mean())/4 if len(d) else 0.
    for threshold in (.04,.009):
        error = (angle+heading+pi/4)%(pi/2)-pi/4
        valid = np.abs(error)<threshold
        if valid.sum()<100:
            raise RuntimeError('No consistent surveyed wall directions')
        heading -= np.median(error[valid])
    xmin,xmax,ymin,ymax = survey.bounds
    candidates = []
    for yaw in heading+np.arange(4)*pi/2:
        x,y = rotate(p, yaw).T
        try:
            cx = _peak(np.r_[xmin-x, xmax-x])
            cy = _peak(np.r_[ymin-y, ymax-y])
        except RuntimeError:
            continue
        if not xmin<cx<xmax or not ymin<cy<ymax:
            continue
        ex = np.minimum(abs(cx+x-xmin), abs(cx+x-xmax))
        ey = np.minimum(abs(cy+y-ymin), abs(cy+y-ymax))
        if min((ex<.12).sum(), (ey<.12).sum())<40 or (np.minimum(ex,ey)<.12).sum()<150:
            continue
        pose = (cx,cy,float(yaw))
        n, coverage = survey.evidence(reflectors, pose)
        if n>=2 and coverage>.65:
            candidates.append(pose)
    if len(candidates)!=1:
        raise RuntimeError('Global recovery needs a unique landmark hypothesis')
    return candidates[0]
