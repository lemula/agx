using System;
using System.Collections.Generic;
using System.Diagnostics;
using UnityEngine;

namespace LoaderWork
{
    public readonly struct LoaderMap
    {
        public readonly Rect Bounds;
        public readonly Rect[] Obstacles;
        public readonly float RearLength, FrontLength;

        public LoaderMap(LoaderYard yard)
        {
            Bounds = yard.DriveBounds;
            RearLength = yard.Vehicle.RearLength;
            FrontLength = yard.Vehicle.FrontLength;
            var obstacles = new List<Rect>();
            foreach (var box in yard.Obstacles)
            {
                if (box == null || !box.isActiveAndEnabled) continue;
                Vector2 min = Vector2.one * float.PositiveInfinity;
                Vector2 max = Vector2.one * float.NegativeInfinity;
                for (int x = -1; x <= 1; x += 2)
                    for (int z = -1; z <= 1; z += 2)
                    {
                        var corner = new Vector3(x * box.HalfExtents.x, 0, z * box.HalfExtents.z);
                        Vector2 point = WorkPose.ToMap(box.transform.TransformPoint(corner));
                        min = Vector2.Min(min, point);
                        max = Vector2.Max(max, point);
                    }
                obstacles.Add(Rect.MinMaxRect(min.x, min.y, max.x, max.y));
            }
            Obstacles = obstacles.ToArray();
        }

        public WorkPose Integrate(WorkPose current, float speed, float rate, float dt)
        {
            float phi = Mathf.Clamp(current.Articulation + rate * dt, -LoaderActuation.AngleLimit, LoaderActuation.AngleLimit);
            rate = (phi - current.Articulation) / dt;
            float middle = (phi + current.Articulation) * .5f;
            float yawRate = (speed * Mathf.Sin(middle) - FrontLength * rate) /
                            (FrontLength + RearLength * Mathf.Cos(middle));
            float heading = current.Yaw + .5f * yawRate * dt;
            Vector2 position = current.Point + new Vector2(Mathf.Cos(heading), Mathf.Sin(heading)) * (speed * dt);
            return new WorkPose(position, Angles.Wrap(current.Yaw + yawRate * dt), phi);
        }

        public float Clearance(WorkPose pose)
        {
            Vector2 rearHeading = pose.Heading;
            float frontYaw = pose.Yaw + pose.Articulation;
            Vector2 frontHeading = new Vector2(Mathf.Cos(frontYaw), Mathf.Sin(frontYaw));
            Vector2 joint = pose.Point + RearLength * rearHeading;
            float clearance = Disc(pose.Point - .22f * rearHeading, .40f);
            clearance = Mathf.Min(clearance, Disc(pose.Point + .13f * rearHeading, .40f));
            clearance = Mathf.Min(clearance, Disc(joint + .23f * frontHeading, .40f));
            clearance = Mathf.Min(clearance, Disc(joint + .62f * frontHeading, .35f));
            return Mathf.Min(clearance, Disc(joint + .88f * frontHeading, .37f));
        }

        float Disc(Vector2 center, float radius)
        {
            float distance = Mathf.Min(Mathf.Min(center.x - Bounds.xMin, Bounds.xMax - center.x),
                Mathf.Min(center.y - Bounds.yMin, Bounds.yMax - center.y));
            foreach (Rect obstacle in Obstacles)
            {
                float x = Mathf.Abs(center.x - obstacle.center.x) - obstacle.width * .5f;
                float y = Mathf.Abs(center.y - obstacle.center.y) - obstacle.height * .5f;
                float dx = Mathf.Max(0, x), dy = Mathf.Max(0, y);
                float gap = Mathf.Sqrt(dx * dx + dy * dy) + Mathf.Min(0, Mathf.Max(x, y));
                distance = Mathf.Min(distance, gap);
            }
            return distance - radius;
        }
    }

    static class Angles
    {
        public static float Wrap(float value) => Mathf.Repeat(value + Mathf.PI, 2 * Mathf.PI) - Mathf.PI;
    }

    public static class ArticulatedSearch
    {
        const float SearchSpeed = .33f, Interval = .17f;
        static readonly float[] Targets = { -.41f, -.23f, 0, .23f, .41f };
        public const float TransitMargin = .10f;

        sealed class Node
        {
            public readonly WorkPose Pose;
            public readonly Node Parent;
            public readonly WorkPose[] Samples;
            public readonly float Cost, Priority;
            public Node(WorkPose pose, Node parent, WorkPose[] samples, float cost, float priority)
            {
                Pose = pose;
                Parent = parent;
                Samples = samples;
                Cost = cost;
                Priority = priority;
            }
        }

        public static WorkPose[] Find(LoaderMap map, WorkPose start, WorkPose goal, int direction)
        {
            if (map.Clearance(start) < TransitMargin || map.Clearance(goal) < TransitMargin)
                throw new InvalidOperationException("Transit start or finish is inside the clearance margin.");
            WorkPose[] smooth = ParallelLaneChange(map, start, goal, direction);
            if (smooth != null) return smooth;
            if (Vector2.Distance(start.Point, goal.Point) > 1.6f)
            {
                var anchor = goal;
                anchor.Point -= goal.Heading * direction * 1.00f;
                var curve = Connect(map, start, anchor, direction, 9);
                if (curve != null)
                {
                    var straight = Connect(map, anchor, goal, direction);
                    if (straight != null)
                    {
                        var direct = new List<WorkPose> { start };
                        direct.AddRange(curve);
                        direct.AddRange(straight);
                        return direct.ToArray();
                    }
                }
            }
            var frontier = new List<Node>();
            var visited = new Dictionary<(int, int, int, int), float>();
            Push(frontier, new Node(start, null, new[] { start }, 0, 0));
            var timer = Stopwatch.StartNew();
            while (frontier.Count > 0 && timer.Elapsed.TotalSeconds < 8)
            {
                Node current = Pop(frontier);
                var key = Key(current.Pose);
                if (visited.TryGetValue(key, out float old) && old < current.Cost - .0001f) continue;
                WorkPose[] tail = Connect(map, current.Pose, goal, direction);
                if (tail != null)
                {
                    var chain = new Stack<Node>();
                    for (Node node = current; node != null; node = node.Parent) chain.Push(node);
                    var path = new List<WorkPose>();
                    while (chain.Count > 0) path.AddRange(chain.Pop().Samples);
                    path.AddRange(tail);
                    return path.ToArray();
                }
                foreach (float target in Targets)
                {
                    WorkPose pose = current.Pose;
                    var samples = new WorkPose[7];
                    bool safe = true;
                    for (int i = 0; i < samples.Length; i++)
                    {
                        float rate = Mathf.Clamp((target - pose.Articulation) / Interval,
                            -LoaderActuation.RateLimit, LoaderActuation.RateLimit);
                        pose = map.Integrate(pose, direction * SearchSpeed, rate, Interval);
                        samples[i] = pose;
                        if (map.Clearance(pose) < TransitMargin)
                        {
                            safe = false;
                            break;
                        }
                    }
                    if (!safe) continue;
                    float cost = current.Cost + .393f + .065f * Mathf.Abs(target);
                    var index = Key(pose);
                    if (visited.TryGetValue(index, out old) && old <= cost) continue;
                    visited[index] = cost;
                    Vector2 offset = goal.Point - pose.Point;
                    float priority = cost + 1.65f * offset.magnitude +
                        .90f * Mathf.Abs(Angles.Wrap(goal.Yaw - pose.Yaw)) +
                        .25f * Mathf.Abs(pose.Articulation);
                    Push(frontier, new Node(pose, current, samples, cost, priority));
                }
            }
            throw new InvalidOperationException($"No articulated route from {start.Point:F2} to {goal.Point:F2}.");
        }

        static WorkPose[] ParallelLaneChange(LoaderMap map, WorkPose start, WorkPose goal, int direction)
        {
            Vector2 heading = goal.Heading;
            Vector2 side = new Vector2(-heading.y, heading.x);
            float travel = direction * Vector2.Dot(goal.Point - start.Point, heading);
            float shift = Vector2.Dot(goal.Point - start.Point, side);
            const float tail = .90f;
            float curveLength = travel - tail;
            if (curveLength < 2 || Mathf.Abs(shift) < .12f ||
                Mathf.Abs(Angles.Wrap(start.Yaw - goal.Yaw)) > .16f) return null;
            int count = Mathf.CeilToInt(travel / .04f) + 1;
            var samples = new WorkPose[count];
            for (int i = 0; i < count; ++i)
            {
                float along = travel * i / (count - 1);
                float t = Mathf.Clamp01(along / curveLength);
                float blend = t*t*t * (10 + t * (-15 + 6*t));
                float slope = 30 * t*t * (1-t)*(1-t) * shift / curveLength;
                float yaw = goal.Yaw + Mathf.Atan(direction * slope);
                samples[i] = new WorkPose(start.Point + direction * along * heading + shift * blend * side, yaw);
            }
            // Integrating the articulation equation from the endpoint yields the
            // hinge angle required for the prescribed rear-axle curve in forward travel.
            if (direction > 0)
            {
                for (int i = count - 2; i >= 0; i--)
                {
                    WorkPose next = samples[i + 1];
                    float ds = Vector2.Distance(next.Point, samples[i].Point);
                    float turn = Angles.Wrap(next.Yaw - samples[i].Yaw);
                    float dPhi = (ds * Mathf.Sin(next.Articulation) -
                        (map.FrontLength + map.RearLength * Mathf.Cos(next.Articulation)) * turn) / map.FrontLength;
                    samples[i].Articulation = next.Articulation - dPhi;
                }
            }
            else
            {
                samples[0].Articulation = start.Articulation;
                for (int i = 1; i < count; i++)
                {
                    WorkPose previous = samples[i - 1];
                    float ds = Vector2.Distance(previous.Point, samples[i].Point);
                    float turn = Angles.Wrap(samples[i].Yaw - previous.Yaw);
                    float dPhi = (-ds * Mathf.Sin(previous.Articulation) -
                        (map.FrontLength + map.RearLength * Mathf.Cos(previous.Articulation)) * turn) / map.FrontLength;
                    samples[i].Articulation = previous.Articulation + dPhi;
                }
            }
            foreach (WorkPose sample in samples)
                if (Mathf.Abs(sample.Articulation) > LoaderActuation.AngleLimit + .015f ||
                    map.Clearance(sample) < TransitMargin) return null;
            samples[count - 1] = goal;
            return samples;
        }

        static WorkPose[] Connect(LoaderMap map, WorkPose start, WorkPose target, int direction, float maxLength = 1.6f)
        {
            Vector2 displacement = target.Point - start.Point;
            float length = displacement.magnitude;
            float forward = Vector2.Dot(displacement, target.Heading) * direction;
            if (length > maxLength || forward < .08f || Mathf.Abs(Angles.Wrap(start.Yaw - target.Yaw)) > .42f)
                return null;
            int count = Mathf.Max(3, Mathf.CeilToInt(length / .045f));
            Vector2 tangent1 = start.Heading * (direction * length);
            Vector2 tangent2 = target.Heading * (direction * length);
            var samples = new WorkPose[count];
            WorkPose previous = start;
            for (int i = 1; i <= count; ++i)
            {
                float t = i / (float)count, t2 = t * t, t3 = t2 * t;
                Vector2 point = (2 * t3 - 3 * t2 + 1) * start.Point + (t3 - 2 * t2 + t) * tangent1 +
                    (-2 * t3 + 3 * t2) * target.Point + (t3 - t2) * tangent2;
                Vector2 tangent = ((6 * t2 - 6 * t) * start.Point + (3 * t2 - 4 * t + 1) * tangent1 +
                    (-6 * t2 + 6 * t) * target.Point + (3 * t2 - 2 * t) * tangent2) * direction;
                float yaw = Mathf.Atan2(tangent.y, tangent.x);
                float curvature = Angles.Wrap(yaw - previous.Yaw) /
                    Mathf.Max(.001f, Vector2.Distance(point, previous.Point)) * direction;
                if (Mathf.Abs(curvature) > .58f) return null;
                var pose = new WorkPose(point, yaw, Mathf.Atan(curvature * (map.FrontLength + map.RearLength)));
                if (map.Clearance(pose) < TransitMargin) return null;
                samples[i - 1] = pose;
                previous = pose;
            }
            samples[count - 1] = target;
            return samples;
        }

        static (int, int, int, int) Key(WorkPose pose) =>
            (Mathf.RoundToInt(pose.Point.x / .20f), Mathf.RoundToInt(pose.Point.y / .20f),
             Mathf.RoundToInt(pose.Yaw / .17f), Mathf.RoundToInt(pose.Articulation / .13f));

        static void Push(List<Node> heap, Node node)
        {
            int index = heap.Count;
            heap.Add(node);
            while (index > 0)
            {
                int parent = (index - 1) / 2;
                if (heap[parent].Priority <= node.Priority) break;
                heap[index] = heap[parent];
                index = parent;
            }
            heap[index] = node;
        }

        static Node Pop(List<Node> heap)
        {
            Node first = heap[0], tail = heap[heap.Count - 1];
            heap.RemoveAt(heap.Count - 1);
            if (heap.Count == 0) return first;
            int index = 0;
            while (index * 2 + 1 < heap.Count)
            {
                int child = index * 2 + 1;
                if (child + 1 < heap.Count && heap[child + 1].Priority < heap[child].Priority) child++;
                if (tail.Priority <= heap[child].Priority) break;
                heap[index] = heap[child];
                index = child;
            }
            heap[index] = tail;
            return first;
        }
    }

    public sealed class LoaderTracking
    {
        readonly WorkPose[] path;
        readonly float[] arc;
        readonly int direction;
        readonly bool protectTransit;
        float progress;
        int segment;
        float shiftedStart, lateralShift;
        float nextRefine;
        public WorkPose Goal => path[path.Length - 1];
        public float Length => arc[arc.Length - 1];
        public bool Overshot(WorkPose pose) =>
            progress >= Length - .12f && direction * Vector2.Dot(pose.Point - Goal.Point, Goal.Heading) > .095f;
        public float Error { get; private set; }
        public float SolveMilliseconds { get; private set; }

        public LoaderTracking(WorkPose[] path, int direction, bool protectTransit)
        {
            if (path.Length < 2) throw new ArgumentException("A route requires two poses.");
            this.path = path;
            this.direction = direction;
            this.protectTransit = protectTransit;
            arc = new float[path.Length];
            for (int i = 1; i < path.Length; i++)
                arc[i] = arc[i - 1] + Vector2.Distance(path[i - 1].Point, path[i].Point);
        }

        public bool AtGoal(WorkPose pose) =>
            Vector2.Distance(pose.Point, Goal.Point) <= .042f &&
            Mathf.Abs(Angles.Wrap(pose.Yaw - Goal.Yaw)) <= 4.8f * Mathf.Deg2Rad &&
            Mathf.Abs(pose.Articulation - Goal.Articulation) <= 7f * Mathf.Deg2Rad;

        public bool Solve(WorkPose pose, float measuredSpeed, float cap, LoaderMap map, out float speed, out float rate)
        {
            long start = Stopwatch.GetTimestamp();
            Project(pose.Point);
            speed = 0;
            rate = 0;
            float lengthLeft = arc[arc.Length - 1] - progress;
            float desiredSpeed = Mathf.Min(cap, Mathf.Sqrt(.42f * Mathf.Max(.0015f, lengthLeft)));
            if (lengthLeft < .4f) desiredSpeed = Mathf.Min(desiredSpeed, .09f);
            float bestCost = float.PositiveInfinity;
            for (int speedIndex = 0; speedIndex < 3; speedIndex++)
            {
                float targetSpeed = direction * desiredSpeed * (1 - speedIndex * .25f);
                for (int steering = -2; steering <= 2; steering++)
                {
                    float travel = progress;
                    WorkPose predicted = pose;
                    float v = measuredSpeed;
                    float cost = speedIndex * .18f + steering * steering * .045f;
                    float first = 0;
                    for (int i = 0; i < 12; i++)
                    {
                        float referenceRate = ReferenceRate(predicted, travel, v,
                            i == 0 && lengthLeft > .45f ? steering * .020f : 0);
                        if (i == 0) first = referenceRate;
                        v = Mathf.MoveTowards(v, targetSpeed, .35f * .15f);
                        predicted = map.Integrate(predicted, v, referenceRate, .15f);
                        if (protectTransit && map.Clearance(predicted) < ArticulatedSearch.TransitMargin)
                        {
                            cost = float.PositiveInfinity;
                            break;
                        }
                        travel = Mathf.Min(arc[arc.Length - 1], travel + Mathf.Abs(v) * .15f);
                        WorkPose reference = LocalAt(travel);
                        float angular = Angles.Wrap(predicted.Yaw - reference.Yaw);
                        cost += 20 * (predicted.Point - reference.Point).sqrMagnitude + 2.5f * angular * angular;
                    }
                    if (cost >= bestCost) continue;
                    bestCost = cost;
                    speed = targetSpeed;
                    rate = first;
                }
            }
            SolveMilliseconds = (float)((Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency);
            return !float.IsInfinity(bestCost) && SolveMilliseconds < 100;
        }

        float ReferenceRate(WorkPose pose, float travel, float speed, float bias)
        {
            WorkPose reference = LocalAt(travel);
            WorkPose upcoming = LocalAt(Mathf.Min(arc[arc.Length - 1], travel + .095f));
            Vector2 left = new Vector2(-reference.Heading.y, reference.Heading.x);
            float lateral = Vector2.Dot(pose.Point - reference.Point, left);
            float hingeCompensation = direction > 0
                ? Mathf.Lerp(.98f, .53f, Mathf.InverseLerp(.075f, .16f, Mathf.Abs(speed)))
                : .53f;
            float headingError = Angles.Wrap(pose.Yaw - reference.Yaw +
                hingeCompensation * (pose.Articulation - reference.Articulation));
            float desired = Mathf.Clamp(upcoming.Articulation - 3.0f * lateral -
                direction * 2.20f * headingError + bias, -LoaderActuation.AngleLimit, LoaderActuation.AngleLimit);
            return Mathf.Clamp(2.25f * (desired - pose.Articulation),
                -LoaderActuation.RateLimit, LoaderActuation.RateLimit);
        }

        public bool RefineIfDue(WorkPose pose, LoaderMap map, float time, out float milliseconds)
        {
            milliseconds = 0;
            if (time < nextRefine) return false;
            nextRefine = time + .5f;
            long start = Stopwatch.GetTimestamp();
            Project(pose.Point);
            shiftedStart = progress;
            lateralShift = 0;
            if (arc[arc.Length - 1] - progress > 1.4f)
            {
                float best = float.PositiveInfinity;
                for (int candidate = -2; candidate <= 2; candidate++)
                {
                    lateralShift = candidate * .045f;
                    float cost = Mathf.Abs(lateralShift) * 12f;
                    for (int i = 1; i <= 10; i++)
                    {
                        float clearance = map.Clearance(LocalAt(progress + i * .09f));
                        if (clearance < ArticulatedSearch.TransitMargin)
                        {
                            cost = float.PositiveInfinity;
                            break;
                        }
                        cost += .005f / Mathf.Max(.015f, clearance - .08f);
                    }
                    if (cost >= best) continue;
                    best = cost;
                    bestShift = lateralShift;
                }
                lateralShift = float.IsInfinity(best) ? 0 : bestShift;
            }
            milliseconds = (float)((Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency);
            return true;
        }

        float bestShift;

        WorkPose LocalAt(float distance)
        {
            var result = At(distance);
            float u = Mathf.Clamp01((distance - shiftedStart) / .95f);
            Vector2 side = new Vector2(-Mathf.Sin(result.Yaw), Mathf.Cos(result.Yaw));
            result.Point += lateralShift * Mathf.Sin(Mathf.PI * u) * side;
            return result;
        }

        WorkPose At(float distance)
        {
            int index = Array.BinarySearch(arc, distance);
            if (index >= 0) return path[index];
            index = Mathf.Clamp(~index, 1, path.Length - 1);
            float t = Mathf.InverseLerp(arc[index - 1], arc[index], distance);
            WorkPose a = path[index - 1], b = path[index];
            return new WorkPose(Vector2.Lerp(a.Point, b.Point, t),
                a.Yaw + Angles.Wrap(b.Yaw - a.Yaw) * t, Mathf.Lerp(a.Articulation, b.Articulation, t));
        }

        void Project(Vector2 point)
        {
            float best = float.PositiveInfinity, chosen = progress;
            int closest = segment;
            for (int i = Mathf.Max(0, segment - 2); i < Mathf.Min(path.Length - 1, segment + 25); ++i)
            {
                Vector2 delta = path[i + 1].Point - path[i].Point;
                float t = Mathf.Clamp01(Vector2.Dot(point - path[i].Point, delta) / Mathf.Max(1e-8f, delta.sqrMagnitude));
                float error = (point - path[i].Point - t * delta).sqrMagnitude;
                if (error >= best) continue;
                best = error;
                chosen = Mathf.Lerp(arc[i], arc[i + 1], t);
                closest = i;
            }
            progress = Mathf.Max(progress, chosen);
            segment = Mathf.Max(segment, closest);
            Error = Mathf.Sqrt(best);
        }
    }
}
