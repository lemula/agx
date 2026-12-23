using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AGXUnity;
using LoaderWork;
using UnityEngine;
using Body = AGXUnity.RigidBody;
using Math = System.Math;

namespace LoaderLpv
{
    public sealed class LpvRun : MonoBehaviour
    {
        enum Phase { Settle, Approach, Prepare, Cut, Curl, Track, Verify, Raise, Dock, Dump, Close, Exit, Lower, Finish }
        [Serializable]
        sealed class Result
        {
            public string route, fault = "";
            public bool success;
            public int segments, commands, contacts;
            public float seconds, maxEndPosition, maxEndYawDeg, maxEndGammaDeg;
            public double mae, p95Ms, pickedKg, depositedKg, residualKg, spillKg;
        }

        readonly Result result = new Result();
        readonly List<double> timings = new List<double>();
        readonly List<Vector3> trail = new List<Vector3>();
        Simulation sim;
        LoaderYard yard;
        LoaderActuation vehicle;
        LoaderMaterialLedger ledger;
        LoaderPhysicsController site;
        Transform rear;
        LpvSolver solver;
        StreamWriter trace;
        string output;
        Phase phase;
        int segment, k, steps;
        float now, entered, stable, initialZ, v, rate, lift, tilt, yaw0, hingeZero;
        Vector2 origin;
        bool brake = true;
        double distanceSum, initialBin, initialOutside, beforeTip;
        Vector3[] bucketVertices;
        Transform bucket;
        public bool Done { get; private set; }
        public bool Success => result.success;

        public void Configure(string route, LoaderMission mission)
        {
            result.route = route;
            if (mission != null)
            {
                yard = mission.Yard;
                vehicle = yard.Vehicle;
                rear = vehicle.RearAxle;
                ledger = new LoaderMaterialLedger(yard);
                var mesh = vehicle.Shovel.GetComponentInChildren<MeshFilter>();
                bucket = mesh.transform;
                bucketVertices = mesh.sharedMesh.vertices;
            }
            else
            {
                site = GameObject.Find("loader").GetComponent<LoaderPhysicsController>();
                site.KeyboardInput = false;
                site.Brake = true;
                site.enabled = false;
                var bodies = site.GetComponentsInChildren<Body>().ToDictionary(r => r.name);
                // The recovered scene stores the wheel centres below their rolling radius.
                // Set the initial ground clearance before AGX initializes its bodies.
                var left = bodies["左后轮"].transform;
                var right = bodies["右后轮"].transform;
                float correction = site.WheelRadii[2] + .002f - left.position.y;
                if (correction > 0) site.transform.position += Vector3.up * correction;
                rear = new GameObject("LPV Rear Axle").transform;
                rear.SetParent(bodies["后车架"].transform, false);
                rear.position = (left.position + right.position) * .5f;
                rear.rotation = Quaternion.LookRotation(Vector3.Cross(Vector3.up, left.position-right.position));
                var adapter = new GameObject("LPV Actuation");
                adapter.SetActive(false);
                adapter.transform.SetParent(site.transform, false);
                vehicle = adapter.AddComponent<LoaderActuation>();
                vehicle.RearAxle = rear;
                vehicle.RearBody = bodies["后车架"];
                vehicle.FrontBody = bodies["前车架"];
                vehicle.FrontAxle = new GameObject("LPV Front Axle").transform;
                vehicle.FrontAxle.SetParent(vehicle.FrontBody.transform,false);
                vehicle.FrontAxle.position = .5f*(bodies["左前轮"].transform.position + bodies["右前轮"].transform.position);
                vehicle.FrontAxle.rotation = Quaternion.LookRotation(Vector3.Cross(Vector3.up,
                    bodies["左前轮"].transform.position - bodies["右前轮"].transform.position));
                vehicle.Steering = site.SteeringHinge;
                vehicle.Wheels = site.WheelHinges;
                vehicle.LiftLeft = site.LiftCylinders[0];
                vehicle.LiftRight = site.LiftCylinders[1];
                vehicle.Curl = site.TiltCylinder;
                vehicle.Shovel = site.GetComponentInChildren<AGXUnity.Model.DeformableTerrainShovel>();
                vehicle.Contacts = site.ContactMaterials;
                vehicle.FrontLength = .36871096f;
                vehicle.RearLength = .3699187f;
                adapter.SetActive(true);
                origin = WorkPose.ToMap(rear.position);
                yaw0 = Mathf.Atan2(-rear.forward.x, rear.forward.z);
            }
            // On the rigid site the motor differential imposes the hinge encoder model.
            // On the loose surface use the geometric axle directions for the slip-free model.
            if (site != null) return;
            var wheels = vehicle.gameObject
                .GetComponentsInChildren<Body>().ToDictionary(b => b.name);
            var frontLeft = wheels["左前轮"].transform.position - wheels["右前轮"].transform.position;
            var rearLeft = wheels["左后轮"].transform.position - wheels["右后轮"].transform.position;
            hingeZero = -Vector3.SignedAngle(rearLeft, frontLeft, Vector3.up) * Mathf.Deg2Rad;
            Debug.Log($"LPV geometric hinge offset {hingeZero:F5}");
        }

        void Start()
        {
            try
            {
                output = Environment.GetEnvironmentVariable("LPV_OUTPUT") ?? Path.GetFullPath("Library/LpvResults");
                Directory.CreateDirectory(output);
                trace = new StreamWriter(Path.Combine(output,result.route+".csv"));
                trace.WriteLine("time,phase,segment,k,x,y,yaw,gamma,v_cmd,rate_cmd,x_ref,y_ref,yaw_ref,gamma_ref,distance,solve_ms,bucket_kg,bin_kg");
                sim = Simulation.Instance.GetInitialized<Simulation>();
                Time.fixedDeltaTime = .01f;
                sim.TimeStep = Time.fixedDeltaTime;
                vehicle.Initialize();
                if (yard != null)
                {
                    yard.Terrain.GetInitialized<AGXUnity.Model.DeformableTerrain>();
                    Carry();
                }
                else { lift = -.021f; tilt = -.032f; }
                solver = new LpvSolver(result.route);
                sim.StepCallbacks.PreStepForward += Step;
                sim.ContactCallbacks.OnContact(Contact);
                Enter(Phase.Settle);
            }
            catch (System.Exception ex) { Finish(ex.ToString()); }
        }

        float[] State()
        {
            Vector2 p = WorkPose.ToMap(rear.position)-origin;
            float c = Mathf.Cos(yaw0), s = Mathf.Sin(yaw0);
            float yaw = Mathf.Atan2(-rear.forward.x,rear.forward.z)-yaw0;
            float hinge = vehicle.Articulation + hingeZero;
            return new[] { c*p.x+s*p.y, -s*p.x+c*p.y, Mathf.Atan2(Mathf.Sin(yaw),Mathf.Cos(yaw)), hinge };
        }

        bool Contact(ref ContactData data)
        {
            if (Done || data.Component1 == null || data.Component2 == null) return false;
            var root = site != null ? site.transform : vehicle.transform;
            bool a = data.Component1.transform.IsChildOf(root);
            bool b = data.Component2.transform.IsChildOf(root);
            if (a == b) return false;
            var other = a ? data.Component2 : data.Component1;
            if (site != null ? other.name == "Ground" : other == yard.Terrain) return false;
            ++result.contacts;
            Finish("contact: " + other.name);
            return false;
        }

        void Step()
        {
            if (Done) return;
            try
            {
                now = steps * .01f;
                if (steps++ % 20 == 0) Tick();
                if (Done) return;
                vehicle.Apply(v,rate,brake,lift,tilt);
            }
            catch (System.Exception ex) { Finish(ex.ToString()); }
        }

        void Enter(Phase next)
        {
            phase = next;
            entered = now;
            stable = -1;
            k = 0;
            v = rate = 0;
            brake = true;
            Debug.Log($"LPV {result.route} {next} segment={segment} t={now:F2}");
        }

        void Carry() { lift = yard.TravelLift; tilt = yard.CarryTilt; }
        bool AtTarget => Mathf.Abs(lift-vehicle.Lift)<.0025f && Mathf.Abs(tilt-vehicle.Tilt)<.0025f;
        bool Still => vehicle.IsBraked && Mathf.Abs(vehicle.Speed)<.02f;

        void Straight(float speed)
        {
            v = speed;
            brake = false;
        }

        void Tick()
        {
            if (now-entered>48 || now>270) { Finish("timeout " + phase); return; }
            var state = State();
            if (Vector3.Angle(rear.up,Vector3.up)>12 || Mathf.Abs(state[3])>.425f ||
                (vehicle!=null && vehicle.LiftMismatch>.008f)) { Finish("stability or hinge limit"); return; }
            float elapsed = now-entered;
            v = rate = 0;
            brake = true;
            var m = ledger == null ? default(MaterialReading) : ledger.Read();
            LpvSolver.Solution reply = null;
            var previous = phase;
            int sample = k, leg = segment;
            switch (phase)
            {
                case Phase.Settle:
                    if (elapsed < 2) break;
                    if (site != null) Enter(Phase.Track);
                    else
                    {
                        initialBin = m.Bin;
                        initialOutside = m.Outside;
                        Enter(Phase.Approach);
                    }
                    break;
                case Phase.Track:
                    reply = Track(state);
                    break;
                case Phase.Approach:
                    if (state[0] < 1.01f) Straight(Mathf.Clamp(1.02f-state[0],.035f,.16f));
                    else if (Still) Enter(Phase.Prepare);
                    break;
                case Phase.Prepare:
                    lift = yard.CutLift;
                    tilt = yard.CutTilt;
                    if (AtTarget && Still) { initialZ = state[0]; Enter(Phase.Cut); }
                    break;
                case Phase.Cut:
                    float travel = state[0]-initialZ;
                    float alpha = Mathf.InverseLerp(.59f*yard.CutDistance,yard.CutDistance,travel);
                    lift = Mathf.Lerp(yard.CutLift,yard.TravelLift,alpha);
                    tilt = Mathf.Lerp(yard.CutTilt,yard.CarryTilt,alpha);
                    if (travel >= yard.CutDistance-.038f || m.Bucket >= yard.SingleScoopKg) Enter(Phase.Curl);
                    else if (elapsed>9) Finish("cut stalled");
                    else Straight(.10f);
                    break;
                case Phase.Curl:
                    Carry();
                    if (AtTarget && Still) Enter(Phase.Track);
                    break;
                case Phase.Verify:
                    if (elapsed < .6f || !Still) break;
                    result.pickedKg = m.Bucket;
                    if (m.Bucket < .6*yard.SingleScoopKg) Finish("empty scoop");
                    else Enter(Phase.Track);
                    break;
                case Phase.Raise:
                    lift = yard.HighLift;
                    if (AtTarget && Still) Enter(Phase.Dock);
                    break;
                case Phase.Dock:
                case Phase.Exit:
                    if (!ClearOfBin()) { Finish("bucket or wheel clearance"); break; }
                    bool forward = phase==Phase.Dock;
                    float remaining = forward ? yard.BoxDock.position.z-state[0] : state[0]-yard.BoxExit.position.z;
                    if (remaining > .016f) Straight((forward?1:-1)*Mathf.Min(.05f,remaining));
                    else if (Still)
                    {
                        if (forward)
                        {
                            beforeTip = m.Bucket;
                            if (beforeTip < yard.SingleScoopKg*.6 || m.Bin+yard.ReservedKg>yard.BoxCapacityKg ||
                                m.BinTop > yard.BinInterior.y-.065) Finish("load or bin capacity");
                            else Enter(Phase.Dump);
                        }
                        else Enter(Phase.Lower);
                    }
                    break;
                case Phase.Dump:
                    if (!Still || !ClearOfBin() || !yard.ContainsOpening(vehicle.Shovel.CuttingEdge.Center))
                    { Finish("dump interlock"); break; }
                    tilt = yard.DumpTilt;
                    if (AtTarget && m.Bucket<=.05*beforeTip && m.Bin-initialBin>=.90*beforeTip && m.MovingIntoBin<=.02)
                    {
                        if (stable < 0) stable = now;
                        if (now-stable >= .8f) Enter(Phase.Close);
                    }
                    else stable = -1;
                    if (elapsed>12) Finish("dump mass timeout");
                    break;
                case Phase.Close:
                    tilt = yard.CarryTilt;
                    if (AtTarget && Still) Enter(Phase.Exit);
                    break;
                case Phase.Lower:
                    Carry();
                    if (AtTarget && Still) Enter(Phase.Track);
                    break;
                case Phase.Finish:
                    if (elapsed < 1) break;
                    result.depositedKg = m.Bin-initialBin;
                    result.residualKg = m.Bucket;
                    result.spillKg = Math.Max(0,m.Outside-initialOutside-m.Bucket);
                    Finish(yard != null && (result.depositedKg < .90*result.pickedKg ||
                        result.residualKg>.05*result.pickedKg) ? "final mass balance" : "");
                    break;
            }
            if (Done) return;
            trail.Add(rear.position+Vector3.up*.04f);
            string reference = reply == null ? ",,,,," : FormattableString.Invariant(
                $"{reply.reference[0]},{reply.reference[1]},{reply.reference[2]},{reply.reference[3]},{reply.distance},{solver.LastMs:F4}");
            trace.WriteLine(FormattableString.Invariant(
                $"{now:F2},{previous},{leg},{sample},{state[0]},{state[1]},{state[2]},{state[3]},{v},{rate},{reference},{m.Bucket:F5},{m.Bin:F5}"));
        }

        bool ClearOfBin()
        {
            if (vehicle.Lift > yard.HighLift+.004f || Mathf.Abs(vehicle.Articulation + hingeZero)>.10f ||
                yard.Bin.InverseTransformPoint(vehicle.FrontAxle.position).z+.24f >= -yard.BinInterior.z*.5f-.065f)
                return false;
            foreach (var vertex in bucketVertices)
            {
                var point = bucket.TransformPoint(vertex);
                if (point.y < yard.Bin.position.y+yard.BinInterior.y+.045f && yard.OverBinStructure(point,.02f))
                    return false;
            }
            return true;
        }

        LpvSolver.Solution Track(float[] state)
        {
            var reply = solver.Solve(segment,k,state);
            timings.Add(solver.LastMs);
            distanceSum += reply.distance;
            ++result.commands;
            if (reply.distance>.35f) { Finish("tracking deviation"); return reply; }
            if (k++ < reply.count)
            {
                v = reply.v;
                rate = reply.rate;
                brake = false;
                return reply;
            }
            var goal = reply.goal;
            float position = Vector2.Distance(new Vector2(state[0],state[1]),new Vector2(goal[0],goal[1]));
            float yaw = Mathf.Abs(Mathf.DeltaAngle(goal[2]*Mathf.Rad2Deg,state[2]*Mathf.Rad2Deg));
            float gamma = Mathf.Abs(goal[3]-state[3])*Mathf.Rad2Deg;
            if (position>.05f || yaw>4 || gamma>4)
            {
                if (k>reply.count+15) Finish($"endpoint {segment}: {position:F3} m {yaw:F2} deg {gamma:F2} deg");
                else { v=reply.v; rate=reply.rate; brake=false; }
                return reply;
            }
            result.maxEndPosition = Mathf.Max(result.maxEndPosition,position);
            result.maxEndYawDeg = Mathf.Max(result.maxEndYawDeg,yaw);
            result.maxEndGammaDeg = Mathf.Max(result.maxEndGammaDeg,gamma);
            result.segments = ++segment;
            if (segment==4) Enter(Phase.Finish);
            else if (yard!=null && segment==1) Enter(Phase.Verify);
            else if (yard!=null && segment==2) Enter(Phase.Raise);
            else Enter(Phase.Track);
            return reply;
        }

        void Finish(string fault)
        {
            if (Done) return;
            Done = true;
            result.fault = fault;
            result.success = fault=="" && segment==4;
            result.seconds = now;
            if (vehicle!=null) vehicle.Hold();
            if (timings.Count>0)
            {
                result.mae = distanceSum/timings.Count;
                timings.Sort();
                result.p95Ms = timings[(int)Math.Ceiling(.95*timings.Count)-1];
            }
            trace?.Flush();
            string json = JsonUtility.ToJson(result,true);
            Debug.Log("LPV result " + json);
            if (output != null) File.WriteAllText(Path.Combine(output,result.route+".json"),json);
        }

        void OnGUI()
        {
            if (Application.isBatchMode) return;
            GUILayout.BeginArea(new Rect(12,12,400,125),GUI.skin.box);
            GUILayout.Label($"LPV-MPC   {result.route}   {now:F1} s   {phase}   {segment}/4");
            GUILayout.Label($"v = {v:F3} m/s    dγ/dt = {rate:F3} rad/s");
            if (Done) GUILayout.Label(Success ? $"完成   MAE {result.mae:F3} m   入箱 {result.depositedKg:F2} kg" : result.fault);
            GUILayout.EndArea();
        }

        void OnDrawGizmos()
        {
            Gizmos.color = Color.cyan;
            for (int i=1; i<trail.Count; ++i) Gizmos.DrawLine(trail[i-1],trail[i]);
        }

        void OnDisable()
        {
            if (sim!=null)
            {
                sim.StepCallbacks.PreStepForward -= Step;
                sim.ContactCallbacks.Remove(Contact);
            }
            trace?.Dispose();
            solver?.Dispose();
        }
    }
}
