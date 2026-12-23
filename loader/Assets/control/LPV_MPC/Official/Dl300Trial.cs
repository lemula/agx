using System;
using System.IO;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEngine;

namespace LoaderLpv
{
    public sealed class Dl300Trial : MonoBehaviour
    {
        public enum Controller { LPV, LTI, NL }
        public Controller Mode;
        public WheelLoader Loader;
        public Transform Truck, Pile, Cargo, Bed;
        public bool Done { get; private set; }
        public bool Success { get; private set; }
        public LineRenderer Trace;
        Simulation sim;
        float atTruck, atPile;
        bool unloading;
        RigidBody rear;
        Transform axle, front;
        TargetSpeedController steer;
        LpvSolver solver;
        StreamWriter trace;
        int tick = -100, contacts;
        float speed, rate, distance, total;
        string status = "Settling";
        const float Dt = .01f;
        const int Hold = 20;

        static Transform Marker(RigidBody body, RigidBody left, RigidBody right)
        {
            var t = new GameObject("Axle centre").transform;
            t.SetParent(body.transform,false);
            t.position = (left.transform.position+right.transform.position)*.5f;
            t.rotation = Quaternion.LookRotation(Vector3.right);
            return t;
        }

        void Start()
        {
            try {
                if (Application.isBatchMode && Enum.TryParse(Environment.GetEnvironmentVariable("LPV_MODE"),out Controller mode)) Mode = mode;
                sim = Simulation.Instance.GetInitialized<Simulation>();
                Time.fixedDeltaTime = sim.TimeStep = Dt;
                Loader.GetInitialized<WheelLoader>();
                rear = Loader.GetComponentsInChildren<RigidBody>().First(b=>b.name=="RearBody");
                axle = Marker(rear,Loader.LeftRearWheel,Loader.RightRearWheel);
                front = Marker(Loader.FrontBody,Loader.LeftFrontWheel,Loader.RightFrontWheel);
                Loader.SteeringHinge.GetController<LockController>().Enable = false;
                steer = Loader.SteeringHinge.GetController<TargetSpeedController>();
                steer.Enable = true;
                steer.Speed = 0;
                solver = new LpvSolver("official",Mode.ToString());
                var folder = Environment.GetEnvironmentVariable("LPV_OUTPUT") ?? Path.GetFullPath("Library/LpvResults");
                Directory.CreateDirectory(folder);
                trace = new StreamWriter(Path.Combine(folder,"official_"+Mode+".csv")) { AutoFlush=true };
                trace.WriteLine("time,segment,k,x,y,yaw,gamma,v,v_cmd,rate_cmd,x_ref,y_ref,yaw_ref,gamma_ref,distance,solve_ms,contacts,in_bed");
                sim.ContactCallbacks.OnContact(Contact);
                sim.StepCallbacks.PreStepForward += Step;
            } catch (System.Exception e) { Finish(false,e.ToString()); }
        }

        bool Contact(ref ContactData data)
        {
            if (Done || !data.Component1 || !data.Component2) return false;
            var a = data.Component1.transform;
            var b = data.Component2.transform;
            if (b.IsChildOf(Loader.transform)) (a,b)=(b,a);
            if (a.IsChildOf(Loader.transform) && (b.IsChildOf(Truck)||b.IsChildOf(Pile))) {
                if (contacts++ == 0) Debug.Log("First collision " + tick + " " + a.name + " with " + b.name);
            }
            return false;
        }

        static float Heading(Transform t) => Mathf.Atan2(t.forward.z,t.forward.x);
        float Speed => Vector3.Dot(rear.LinearVelocity + Vector3.Cross(rear.AngularVelocity,axle.position-rear.transform.position),axle.forward);

        void Actuate()
        {
            steer.Speed = -rate;  // WaistHinge uses rear relative to front.
            var tilt = Loader.TiltPrismatic.GetController<LockController>();
            // The approach gate keeps the tip over the open bed.
            if (!Done && tick>=1860 && tick<1940 && Vector3.Distance(axle.position,new Vector3(-1,.84f,6.4f)) < 1.05f
                && Mathf.Abs(Heading(front)-Mathf.PI/2)<.13f) unloading=true;
            if (tick>=2020 || Done) unloading=false;
            float target = unloading ? .19f : 0;
            tilt.Position = Mathf.MoveTowards(tilt.Position,target,.25f*Dt);
            int sign = speed >= 0 ? 1 : -1;
            float err = Mathf.Abs(speed)-sign*Speed;
            bool stop = Mathf.Abs(speed)<.025f;
            Loader.GearBox.setGear(sign>0 ? 1 : 0);
            Loader.Engine.setThrottle(stop ? 0 : Mathf.Clamp01(1.5f*err));
            float force = stop ? 150000f : Mathf.Clamp(-err*28000,0,150000);
            var brake = Loader.BrakeHinge.getMotor1D();
            brake.setEnable(force>0);
            brake.setSpeed(0);
            brake.setForceRange(-force,force);
        }

        void Step()
        {
            if (Done) return;
            try {
                if (tick>=0 && tick%Hold==0) Sample();
                if (!Done) Actuate();
                ++tick;
            } catch (System.Exception ex) { Finish(false,ex.ToString()); }
        }

        int InBed()
        {
            int count=0;
            foreach (Transform t in Cargo) {
                var delta=t.position-Bed.position;
                if (delta.x > -2.6f && delta.x < 2.33f && Mathf.Abs(delta.z)<1.17f && delta.y>-.41f && delta.y<1.1f) count++;
            }
            return count;
        }

        void Sample()
        {
            int i=tick/Hold, segment=Mathf.Min(i/50,3), k=i-segment*50;
            var p=axle.position;
            float yaw=Heading(axle), gamma=Heading(front)-yaw;
            if (Trace) {
                Trace.positionCount=i+1;
                Trace.SetPosition(i,new Vector3(p.x,.055f,p.z));
            }
            var pose=new[]{p.x,p.z,yaw,gamma};
            var cmd=solver.Solve(segment,k,pose);
            speed=cmd.v;
            rate=cmd.rate;
            distance=cmd.distance;
            if (i>0) total+=distance;
            var r=cmd.reference;
            trace.WriteLine(FormattableString.Invariant($"{i*.2:F1},{segment},{k},{p.x},{p.z},{yaw},{gamma},{Speed},{speed},{rate},{r[0]},{r[1]},{r[2]},{r[3]},{distance},{solver.LastMs:F4},{contacts},{InBed()}"));
            status = (segment<2 ? "To truck" : "To pile") + (segment%2==0 ? " / reverse" : " / forward");
            if (unloading) status="Tipping bucket";
            float stopError = Vector2.Distance(new Vector2(p.x,p.z),new Vector2(r[0],r[1]));
            if (i==100) atTruck=stopError;
            if (i==200) {
                atPile=stopError;
                bool ok=contacts==0 && total/200 < .20f && atTruck < .25f && atPile < .25f && InBed()==Cargo.childCount;
                Finish(ok,$"Mean {total/200:F3} m   |   Contacts {contacts}   |   Bed {InBed()}/{Cargo.childCount}");
            }
        }

        void Finish(bool ok,string message)
        {
            if (Done) return;
            Done=true;
            Success=ok;
            status=message;
            speed=rate=0;
            if (steer!=null && Loader.BrakeHinge!=null) Actuate();
            trace?.Dispose();
            solver?.Dispose();
            if (ok) Debug.Log("DL300 "+Mode+" "+message); else Debug.LogError("DL300 "+Mode+" "+message);
        }

        void OnDestroy()
        {
            if (sim != null) sim.StepCallbacks.PreStepForward -= Step;
            if (!Done) { trace?.Dispose(); solver?.Dispose(); }
        }

        void LateUpdate()
        {
            var cam=Camera.main;
            if (cam && cam.orthographic)
                cam.orthographicSize=Mathf.Max(12.6f,16.4f/cam.aspect);
        }

        void OnGUI()
        {
            GUI.Box(new Rect(12,Screen.height-70,Mathf.Min(324,Screen.width-24),60),
                $"DL300    /    {Mode}-MPC    /    {Mathf.Max(0,tick)*Dt:F1} s    /    {distance:F3} m\n{status}\nWhite   Reference      Cyan   Rear axle");
        }
    }
}
