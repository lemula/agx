using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using AGXUnity;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace LoaderWork
{
    [DisallowMultipleComponent]
    public sealed class LoaderMission : MonoBehaviour
    {
        enum Step
        {
            Settle, Reserve, Approach, Prepare, Cut, Curl, BackClear, VerifyLoad, Transit,
            Raise, Inching, Dump, Close, BackFromBin, Lower, Retreat, Return, Complete
        }

        [Serializable]
        public sealed class Round
        {
            public int number, attempt;
            public float time, duration, maximumPositionError, maximumYawErrorDegrees, minimumTransportClearance;
            public double pickedKg, beforeDumpKg, residualKg, depositedKg, spilledKg, sourceLossKg, massErrorKg;
        }

        [Serializable]
        public sealed class Report
        {
            public string outcome, phase, fault;
            public int cycles, contacts, groundContactFrames;
            public float simulationSeconds, trackingRmse, minTransitClearance, mpcP95Ms, localP95Ms;
            public Round[] rounds;
        }

        public LoaderYard Yard;
        public bool AutoStart = true, ShowPanel = true;
        public bool ExternalReservation;
        public bool ReservationGranted { get; set; }
        public bool Inhibited { get; set; }
        public bool LinkPaused { get; set; }
        public string Phase => step.ToString();
        public string Fault { get; private set; } = "";
        public bool Finished { get; private set; }
        public bool HasReservation { get; private set; }
        public bool Paused { get; private set; }
        public int Completed => results.Count;
        public int ObstacleContacts { get; private set; }
        public MaterialReading Material { get; private set; }
        public WorkPose Pose => WorkPose.Read(Yard.Vehicle);

        LoaderActuation vehicle;
        Simulation simulation;
        LoaderMaterialLedger ledger;
        LoaderTracking tracking;
        Task<WorkPose[]> planning;
        MeshFilter bucketMesh;
        Vector3[] bucketVertices;
        Step step;
        readonly List<Round> results = new List<Round>();
        readonly List<float> mpcTimes = new List<float>();
        readonly List<float> localTimes = new List<float>();
        float started, now, stopSince = -1, nextControl, nextMaterial, stableSince = -1, pausedAt;
        float liftTarget, tiltTarget, speedTarget, steerRate;
        float minClearance = float.PositiveInfinity;
        double trackingSum;
        int trackingSamples, groundContacts, attempt;
        bool brake = true;
        bool running;
        float cutStart, progressTime, progressPosition, slipSince = -1;
        MaterialReading roundStart, beforeTip;
        WorkPose sourceApproach;
        double pickMass, afterTip, deposited;
        float roundStarted, lastPoseError, lastYawError, roundClearance;
        string tracePath;
        StreamWriter trace;
        float nextTrace;

        void Start()
        {
            if (!AutoStart) return;
            Initialize();
        }

        public void Initialize()
        {
            if (running) return;
            vehicle = Yard.Vehicle;
            simulation = Simulation.Instance.GetInitialized<Simulation>();
            simulation.TimeStep = .01f;
            vehicle.Initialize();
            Yard.Terrain.GetInitialized<AGXUnity.Model.DeformableTerrain>();
            ledger = new LoaderMaterialLedger(Yard);
            bucketMesh = vehicle.Shovel.GetComponentInChildren<MeshFilter>();
            bucketVertices = bucketMesh.sharedMesh.vertices;
            simulation.StepCallbacks.PreStepForward += BeforeStep;
            simulation.ContactCallbacks.OnContact(OnContact);
            liftTarget = vehicle.Lift;
            tiltTarget = vehicle.Tilt;
            tracePath = Environment.GetEnvironmentVariable("LOADER_WORK_TRACE");
            if (!string.IsNullOrEmpty(tracePath))
            {
                trace = new StreamWriter(tracePath);
                trace.WriteLine("time,step,cycle,x,y,yaw,speed,wheel_speed,lift,tilt,phi,bucket_kg,bin_kg,source_kg,grains,brake,contacts");
            }
            running = true;
            Enter(Step.Settle);
        }

        public void SetPaused(bool value)
        {
            if (!running || Paused == value) return;
            Paused = value;
            if (value)
            {
                pausedAt = now;
                vehicle.Hold();
            }
            else
            {
                started += now - pausedAt;
                progressTime += now - pausedAt;
                nextControl = now;
                stopSince = stableSince = -1;
            }
        }

        public void SetLinkHold(bool value)
        {
            if (Inhibited == value) return;
            Inhibited = value;
            if (running && value) vehicle.Hold();
        }

        void BeforeStep()
        {
            float currentTime = (float)simulation.Native.getTimeStamp();
            if (Inhibited && !Paused)
            {
                started += currentTime - now;
                progressTime += currentTime - now;
                stopSince = stableSince = -1;
            }
            now = currentTime;
            if (now >= nextMaterial)
            {
                Material = ledger.Read();
                nextMaterial = now + .1f;
            }
            if (trace != null && now >= nextTrace)
            {
                WorkPose pose = Pose;
                trace.WriteLine(FormattableString.Invariant(
                    $"{now:F3},{step},{Completed + 1},{pose.Point.x:F5},{pose.Point.y:F5},{pose.Yaw:F6},{vehicle.Speed:F5},{vehicle.WheelSpeed:F5},{vehicle.Lift:F5},{vehicle.Tilt:F5},{vehicle.Articulation:F5},{Material.Bucket:F5},{Material.Bin:F5},{Material.Source:F5},{Material.Grains},{vehicle.IsBraked},{ObstacleContacts}"));
                nextTrace = now + .1f;
            }
            if (Finished || Fault != "" || Paused || Inhibited)
            {
                vehicle.Hold();
                return;
            }
            if (HasReservation && ExternalReservation && !ReservationGranted)
            {
                Fail("reservation_lost");
                return;
            }
            if (vehicle.LiftMismatch > .008f || Vector3.Angle(vehicle.RearAxle.up, Vector3.up) > 12)
            {
                Fail("actuator_or_stability_limit");
                return;
            }
            if (now >= nextControl - .0001f)
            {
                nextControl = now + .10f;
                brake = true;
                speedTarget = steerRate = 0;
                Tick();
            }
            if (Fault != "") vehicle.Hold();
            else vehicle.Apply(speedTarget, steerRate, brake, liftTarget, tiltTarget);
        }

        void Tick()
        {
            switch (step)
            {
                case Step.Settle:
                    if (now - started >= 1 && Stopped()) Enter(Step.Reserve);
                    break;
                case Step.Reserve:
                    if (ExternalReservation && !ReservationGranted) return;
                    if (!CapacityAvailable()) return;
                    attempt = 0;
                    if (!Yard.FindSourceApproach(Completed, attempt, out sourceApproach)) return;
                    HasReservation = true;
                    roundStart = Material;
                    roundStarted = now;
                    lastPoseError = lastYawError = 0;
                    roundClearance = float.PositiveInfinity;
                    Carry();
                    Enter(Step.Approach);
                    break;
                case Step.Approach:
                    Carry();
                    if (Navigate(sourceApproach, 1, .35f)) Enter(Step.Prepare);
                    break;
                case Step.Prepare:
                    SetMechanism(Yard.CutLift, Yard.CutTilt);
                    if (AtMechanism() && Stopped())
                    {
                        cutStart = vehicle.RearAxle.position.z;
                        var goal = sourceApproach;
                        goal.Point += goal.Heading * Yard.CutDistance;
                        Straight(goal, 1);
                        progressTime = now;
                        progressPosition = cutStart;
                        slipSince = -1;
                        Enter(Step.Cut, keepRoute: true);
                    }
                    break;
                case Step.Cut:
                    float moved = vehicle.RearAxle.position.z - cutStart;
                    float curl = Mathf.Clamp01((moved - Yard.CutDistance * .59f) / (Yard.CutDistance * .41f));
                    SetMechanism(Mathf.Lerp(Yard.CutLift, Yard.TravelLift, curl),
                        Mathf.Lerp(Yard.CutTilt, Yard.CarryTilt, curl));
                    if (vehicle.RearAxle.position.z - progressPosition > .024f)
                    {
                        progressPosition = vehicle.RearAxle.position.z;
                        progressTime = now;
                    }
                    bool slipping = Mathf.Abs(vehicle.WheelSpeed - vehicle.Speed) > .055f && Mathf.Abs(vehicle.Speed) < .025f;
                    if (slipping && slipSince < 0) slipSince = now;
                    if (!slipping) slipSince = -1;
                    if (moved > Yard.CutDistance - .038f || Material.Bucket > Yard.SingleScoopKg ||
                        (Material.Bucket > .8 && now - progressTime > 1.3f))
                        Enter(Step.Curl);
                    else if (now - progressTime > 3 || slipSince >= 0 && now - slipSince > 2)
                        Fail("cut_stalled");
                    else Follow(.10f, false);
                    break;
                case Step.Curl:
                    Carry();
                    if (AtMechanism() && Stopped())
                    {
                        var exit = Yard.Station(Yard.ReverseClear);
                        exit.Point.y = sourceApproach.Point.y;
                        Straight(exit, -1);
                        Enter(Step.BackClear, keepRoute: true);
                    }
                    break;
                case Step.BackClear:
                    Carry();
                    if (Follow(.15f, false)) Enter(Step.VerifyLoad);
                    break;
                case Step.VerifyLoad:
                    Carry();
                    if (now - started < .5f || !Stopped()) return;
                    if (Material.Bucket >= Yard.SingleScoopKg * .60)
                    {
                        pickMass = Material.Bucket;
                        Enter(Step.Transit);
                    }
                    else if (++attempt <= 1 && Yard.FindSourceApproach(Completed, attempt, out sourceApproach))
                        Enter(Step.Approach);
                    else Fail("empty_scoop");
                    break;
                case Step.Transit:
                    Carry();
                    if (Navigate(Yard.Station(Yard.BoxApproach), 1, .23f)) Enter(Step.Raise);
                    break;
                case Step.Raise:
                    SetMechanism(Yard.HighLift, Yard.CarryTilt);
                    if (AtMechanism() && Stopped())
                    {
                        Straight(Yard.Station(Yard.BoxDock), 1);
                        Enter(Step.Inching, keepRoute: true);
                    }
                    break;
                case Step.Inching:
                    if (!HighMotionAllowed()) { Fail("raised_bucket_clearance"); return; }
                    if (CrawlHigh(1))
                    {
                        beforeTip = Material;
                        if (beforeTip.Bucket < Yard.SingleScoopKg * .60)
                            Fail("load_lost_in_travel");
                        else if (!CapacityAvailable())
                            Fail("bin_capacity_reserved_unavailable");
                        else Enter(Step.Dump);
                    }
                    break;
                case Step.Dump:
                    if (!vehicle.IsBraked || Mathf.Abs(vehicle.Speed) >= .02f || !HighMotionAllowed() ||
                        !Yard.ContainsOpening(vehicle.Shovel.CuttingEdge.Center))
                    {
                        Fail("dump_interlock");
                        return;
                    }
                    SetMechanism(Yard.HighLift, Yard.DumpTilt);
                    double added = Material.Bin - beforeTip.Bin;
                    if (AtMechanism() && Material.Bucket <= beforeTip.Bucket * .05 &&
                        added >= beforeTip.Bucket * .90 && Material.MovingIntoBin <= .02)
                    {
                        if (stableSince < 0) stableSince = now;
                        if (now - stableSince >= .8f)
                        {
                            afterTip = Material.Bucket;
                            deposited = added;
                            Enter(Step.Close);
                        }
                    }
                    else stableSince = -1;
                    if (now - started > 12) Fail("dump_mass_timeout");
                    break;
                case Step.Close:
                    SetMechanism(Yard.HighLift, Yard.CarryTilt);
                    if (AtMechanism() && Stopped())
                    {
                        Straight(Yard.Station(Yard.BoxExit), -1);
                        Enter(Step.BackFromBin, keepRoute: true);
                    }
                    break;
                case Step.BackFromBin:
                    if (!HighMotionAllowed()) { Fail("raised_exit_clearance"); return; }
                    if (CrawlHigh(-1)) Enter(Step.Lower);
                    break;
                case Step.Lower:
                    Carry();
                    if (AtMechanism() && Stopped()) Enter(Step.Retreat);
                    break;
                case Step.Retreat:
                    if (Navigate(Yard.Station(Yard.ReturnClear), -1, .15f)) Enter(Step.Return);
                    break;
                case Step.Return:
                    var wait = Yard.Station(Yard.Wait);
                    if (Yard.FindSourceApproach(Completed + 1, 0, out var nextEntry))
                        wait = nextEntry;
                    if (Navigate(wait, 1, .24f)) Enter(Step.Complete);
                    break;
                case Step.Complete:
                    CompleteRound();
                    break;
            }
            if (step != Step.Reserve && !Finished && now - started > 140)
                Fail("phase_timeout:" + step);
        }

        void CompleteRound()
        {
            double sourceLoss = roundStart.Source - Material.Source;
            double spill = Math.Max(0, Material.Outside - roundStart.Outside - Material.Bucket);
            var result = new Round
            {
                number = Completed + 1, attempt = attempt + 1, time = now, duration = now - roundStarted,
                pickedKg = pickMass, beforeDumpKg = beforeTip.Bucket, residualKg = afterTip, depositedKg = deposited,
                sourceLossKg = sourceLoss, spilledKg = spill,
                massErrorKg = sourceLoss - (Material.Bin - roundStart.Bin) - Material.Bucket + roundStart.Bucket - spill,
                maximumPositionError = lastPoseError, maximumYawErrorDegrees = lastYawError,
                minimumTransportClearance = float.IsInfinity(roundClearance) ? -1 : roundClearance
            };
            results.Add(result);
            HasReservation = false;
            Debug.Log("Loader round " + JsonUtility.ToJson(result));
            trace?.Flush();
            if (Yard.TargetCycles > 0 && Completed >= Yard.TargetCycles)
                Finished = true;
            else
                Enter(Step.Reserve);
        }

        bool CapacityAvailable() => Yard.BoxCapacityKg - Material.Bin >= Yard.ReservedKg &&
            Material.BinTop < Yard.BinInterior.y - .065f;

        bool CrawlHigh(int direction)
        {
            WorkPose current = Pose;
            WorkPose goal = tracking.Goal;
            float ahead = direction * Vector2.Dot(goal.Point - current.Point, goal.Heading);
            float headingError = Mathf.Abs(Angles.Wrap(current.Yaw - goal.Yaw));
            if (ahead <= .023f)
            {
                if (!Stopped()) return false;
                float distance = Vector2.Distance(current.Point, goal.Point);
                if (distance > .05f || headingError > 5 * Mathf.Deg2Rad)
                {
                    Fail("raised_alignment_failed");
                    return false;
                }
                lastPoseError = Mathf.Max(lastPoseError, distance);
                lastYawError = Mathf.Max(lastYawError, headingError * Mathf.Rad2Deg);
                return true;
            }
            if (headingError > .075f || Mathf.Abs(current.Articulation) > .075f)
            {
                Fail("raised_motion_requires_aligned_chassis");
                return false;
            }
            // Hold the verified hinge alignment while the boom is above the bin.
            speedTarget = direction * Mathf.Min(.05f, 1.1f * ahead);
            steerRate = 0;
            brake = false;
            stopSince = -1;
            return false;
        }

        bool HighMotionAllowed()
        {
            if (!HasReservation || vehicle.Lift > Yard.HighLift + .004f ||
                Mathf.Abs(vehicle.Articulation) > .12f || Mathf.Abs(Pose.Point.y - Yard.Station(Yard.BoxDock).Point.y) > .15f)
                return false;
            float frontAxleInBin = Yard.Bin.InverseTransformPoint(vehicle.FrontAxle.position).z;
            float frontEdge = -Yard.BinInterior.z * .5f - .065f;
            if (frontAxleInBin + .178854f + .06f >= frontEdge) return false;
            float lipHeight = Yard.Bin.position.y + Yard.BinInterior.y;
            foreach (Vector3 vertex in bucketVertices)
            {
                Vector3 world = bucketMesh.transform.TransformPoint(vertex);
                if (world.y < lipHeight + .045f && Yard.OverBinStructure(world, .02f))
                    return false;
            }
            return true;
        }

        void Straight(WorkPose goal, int direction)
        {
            WorkPose start = Pose;
            var heading = goal.Heading;
            var projected = goal.Point - Mathf.Max(.08f, direction * Vector2.Dot(goal.Point - start.Point, heading)) * direction * heading;
            tracking = new LoaderTracking(new[] { new WorkPose(projected, goal.Yaw), goal }, direction, false);
        }

        bool Navigate(WorkPose goal, int direction, float limit)
        {
            if (tracking != null) return Follow(step == Step.Approach && tracking.Length < .65f ? .10f : limit, true);
            if (planning == null)
            {
                var start = Pose;
                float headingError = Mathf.Abs(Angles.Wrap(start.Yaw - goal.Yaw));
                Vector2 error = goal.Point - start.Point;
                if (error.magnitude < .045f && headingError < 4.9f * Mathf.Deg2Rad)
                    return Stopped();
                float along = direction * Vector2.Dot(error, goal.Heading);
                float across = Mathf.Abs(Vector2.Dot(error, new Vector2(-goal.Heading.y, goal.Heading.x)));
                if (step == Step.Approach && along > 0 && along < .6f && across < .035f && headingError < .085f)
                {
                    Straight(goal, direction);
                    return false;
                }
                var map = new LoaderMap(Yard);
                planning = Task.Run(() => ArticulatedSearch.Find(map, start, goal, direction));
                return false;
            }
            if (!planning.IsCompleted) return false;
            if (planning.IsFaulted)
            {
                Fail(planning.Exception.GetBaseException().Message);
                return false;
            }
            var path = planning.Result;
            tracking = new LoaderTracking(path, direction, true);
            planning = null;
            Debug.Log($"Loader planned {step}: {path.Length} samples from {path[0].Point:F3} to {goal.Point:F3}");
            return false;
        }

        bool Follow(float cap, bool isTransit)
        {
            var current = Pose;
            if (tracking.AtGoal(current))
            {
                if (!Stopped()) return false;
                lastPoseError = Mathf.Max(lastPoseError, Vector2.Distance(current.Point, tracking.Goal.Point));
                lastYawError = Mathf.Max(lastYawError, Mathf.Abs(Angles.Wrap(current.Yaw - tracking.Goal.Yaw)) * Mathf.Rad2Deg);
                return true;
            }

            var map = new LoaderMap(Yard);
            float margin = map.Clearance(current);
            if (isTransit)
            {
                if (margin < ArticulatedSearch.TransitMargin)
                {
                    Fail("transport_clearance");
                    return false;
                }
                if (tracking.Overshot(current))
                {
                    Fail("terminal_alignment_failed");
                    return false;
                }
                if (tracking.RefineIfDue(current, map, now, out float refineMs))
                    localTimes.Add(refineMs);
                minClearance = Mathf.Min(minClearance, margin);
                roundClearance = Mathf.Min(roundClearance, margin);
            }
            bool fresh = tracking.Solve(current, vehicle.Speed, cap, map, out speedTarget, out steerRate);
            mpcTimes.Add(tracking.SolveMilliseconds);
            if (!fresh)
            {
                speedTarget = steerRate = 0;
                return false;
            }
            if (isTransit)
            {
                trackingSum += tracking.Error * tracking.Error;
                trackingSamples++;
            }
            brake = false;
            stopSince = -1;
            return false;
        }

        bool Stopped()
        {
            if (!vehicle.IsBraked || Mathf.Abs(vehicle.Speed) >= .02f)
            {
                stopSince = -1;
                return false;
            }
            if (stopSince < 0) stopSince = now;
            return now - stopSince >= .5f;
        }

        bool AtMechanism() => Mathf.Abs(vehicle.Lift - liftTarget) <= .0025f &&
            Mathf.Abs(vehicle.Tilt - tiltTarget) <= .0025f;

        void Carry() => SetMechanism(Yard.TravelLift, Yard.CarryTilt);
        void SetMechanism(float lift, float tilt) { liftTarget = lift; tiltTarget = tilt; }

        void Enter(Step next, bool keepRoute = false)
        {
            step = next;
            started = now;
            stopSince = stableSince = -1;
            if (!keepRoute) tracking = null;
            planning = null;
            Debug.Log($"Loader {Completed + 1} {step} at {now:F2} s");
        }

        void Fail(string reason)
        {
            if (Fault != "") return;
            Fault = reason;
            vehicle.Hold();
            trace?.Flush();
            Debug.LogWarning($"Loader stopped at {step}, {now:F2} s: {reason}");
        }

        bool OnContact(ref ContactData data)
        {
            if (data.Component1 == null || data.Component2 == null) return false;
            bool left = data.Component1.transform.IsChildOf(vehicle.transform);
            bool right = data.Component2.transform.IsChildOf(vehicle.transform);
            if (left == right) return false;
            var other = left ? data.Component2 : data.Component1;
            if (other == Yard.Terrain) groundContacts++;
            foreach (var box in Yard.Obstacles)
                if (other == box)
                {
                    ObstacleContacts++;
                    Fail("physical_contact:" + (left ? data.Component1.name : data.Component2.name) + ":" + other.name);
                    break;
                }
            return false;
        }

        public Report Summarize() => new Report
        {
            outcome = Finished ? "completed" : Fault == "" ? "incomplete" : "fault",
            phase = Phase, fault = Fault, cycles = Completed, contacts = ObstacleContacts,
            groundContactFrames = groundContacts, simulationSeconds = now,
            trackingRmse = trackingSamples > 0 ? (float)Math.Sqrt(trackingSum / trackingSamples) : -1,
            minTransitClearance = float.IsInfinity(minClearance) ? -1 : minClearance,
            mpcP95Ms = Percentile(mpcTimes), localP95Ms = Percentile(localTimes),
            rounds = results.ToArray()
        };

        static float Percentile(List<float> samples)
        {
            if (samples.Count == 0) return -1;
            var ordered = samples.ToArray();
            Array.Sort(ordered);
            return ordered[Mathf.CeilToInt(.95f * ordered.Length) - 1];
        }

        void OnGUI()
        {
            if (!running || !ShowPanel || Application.isBatchMode) return;
            GUILayout.BeginArea(new Rect(12, 12, 355, 215), GUI.skin.box);
            GUILayout.Label($"铲车转运   已完成 {Completed} 轮");
            GUILayout.Label($"阶段 {Phase}   {(Paused ? "暂停" : Finished ? "完成" : "自动")}");
            GUILayout.Label($"车速 {vehicle.Speed:F2} m/s   斗内 {Material.Bucket:F2} kg");
            GUILayout.Label($"箱内 {Material.Bin:F2} kg   箱容量 {Yard.BoxCapacityKg:F0} kg");
            if (Fault != "") GUILayout.Label("故障 " + Fault);
            else if (!Finished && GUILayout.Button(Paused ? "继续" : "暂停")) SetPaused(!Paused);
            GUILayout.EndArea();
        }

        void OnDisable()
        {
            if (!running) return;
            if (simulation != null)
            {
                simulation.StepCallbacks.PreStepForward -= BeforeStep;
                simulation.ContactCallbacks.Remove(OnContact);
            }
            if (vehicle != null) vehicle.Hold();
            trace?.Dispose();
            trace = null;
            running = false;
        }
    }
}
