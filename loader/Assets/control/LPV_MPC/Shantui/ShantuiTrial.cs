using System;
using System.IO;
using AGXUnity;
using UnityEngine;

namespace LoaderLpv
{
    public sealed class ShantuiTrial : MonoBehaviour
    {
        public enum Controller { LPV, LTI, NL }
        public Controller Mode;
        public ShantuiElectricDrive Vehicle;
        public Transform Truck, Pile, Cargo, Bed;
        public bool Done { get; private set; }
        public bool Success { get; private set; }
        public LineRenderer Trace;
        Simulation sim;
        float maxStopError, peakSplit, peakAngle;
        int minRetained;
        bool raised, tipped;
        bool unloading;
        Transform axle, front;

        LpvSolver solver;
        StreamWriter trace;
        int tick = -200, contacts;
        float speed, rate, distance, total;
        string status = "Settling";
        const float Dt = .01f;
        const int Hold = 20;

        void Start()
        {
            try {
                if (Application.isBatchMode && Enum.TryParse(Environment.GetEnvironmentVariable("LPV_MODE"),out Controller mode)) Mode = mode;
                sim = Simulation.Instance.GetInitialized<Simulation>();
                Time.fixedDeltaTime = sim.TimeStep = Dt;
                minRetained=Cargo.childCount;
                Vehicle.Initialize();
                axle=Vehicle.Rear;
                front=Vehicle.Front;
                solver = new LpvSolver("shantui",Mode.ToString());
                var folder = Environment.GetEnvironmentVariable("LPV_OUTPUT") ?? Path.GetFullPath("Library/LpvResults");
                Directory.CreateDirectory(folder);
                trace = new StreamWriter(Path.Combine(folder,"shantui_"+Mode+".csv")) { AutoFlush=true };
                trace.WriteLine("time,segment,k,x,y,yaw,gamma,v,v_cmd,rate_cmd,x_ref,y_ref,yaw_ref,gamma_ref,distance,solve_ms,contacts,in_bed,steer_m,left_m,right_m,tilt_m,steer_N,left_N,right_N,tilt_N,peak_split_m,peak_angle_rad");
                sim.ContactCallbacks.OnContact(Contact);
                sim.StepCallbacks.PreStepForward += Step;
            } catch (System.Exception e) { Finish(false,e.ToString()); }
        }

        bool Contact(ref ContactData data)
        {
            if (Done || !data.Component1 || !data.Component2) return false;
            var a = data.Component1.transform;
            var b = data.Component2.transform;
            if (b.IsChildOf(Vehicle.transform)) (a,b)=(b,a);
            if (a.IsChildOf(Vehicle.transform) && (b.IsChildOf(Truck)||b.IsChildOf(Pile))) {
                if (contacts++ == 0) Debug.Log("First collision " + tick + " " + a.name + " with " + b.name);
            }
            return false;
        }

        static float Heading(Transform t) => Mathf.Atan2(t.forward.z,t.forward.x);
        void Actuate()
        {
            if (Vehicle.Lift>.48f && tick>=1890 && tick<1970 && Vector2.Distance(new Vector2(axle.position.x,axle.position.z),new Vector2(-1,6.4f))<.65f
                && Mathf.Abs(Heading(front)-Mathf.PI/2)<.13f) unloading=true;
            if (tick>=2025) unloading=false;
            float lift=tick>=1150 && tick<2250 ? .494f : .105f;
            float curl=unloading ? -.054f : .064f;
            Vehicle.Drive(speed,rate,lift,curl,Dt);
        }

        void Step()
        {
            if (Done) return;
            try {
                peakSplit=Mathf.Max(peakSplit,Mathf.Abs(Vehicle.LeftLift.Position-Vehicle.RightLift.Position));
                peakAngle=Mathf.Max(peakAngle,Mathf.Abs(Vehicle.Gamma));
                if (peakSplit > .005f || peakAngle > .4364f || contacts>0)
                    throw new InvalidOperationException($"Lift mismatch {peakSplit}, angle {peakAngle}, contacts {contacts}");
                if (tick>=3500) minRetained=Mathf.Min(minRetained,InBed());
                raised |= Vehicle.Lift>.48f;
                tipped |= unloading && Vehicle.Bucket.Position<-.045f;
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
            trace.WriteLine(FormattableString.Invariant($"{i*.2:F1},{segment},{k},{p.x},{p.z},{yaw},{gamma},{Vehicle.Speed},{speed},{rate},{r[0]},{r[1]},{r[2]},{r[3]},{distance},{solver.LastMs:F4},{contacts},{InBed()},{Vehicle.Steering.Position},{Vehicle.LeftLift.Position},{Vehicle.RightLift.Position},{Vehicle.Bucket.Position},{Vehicle.Steering.Force},{Vehicle.LeftLift.Force},{Vehicle.RightLift.Force},{Vehicle.Bucket.Force},{peakSplit},{peakAngle}"));
            status = (segment<2 ? "To truck" : "To pile") + (segment%2==0 ? " / reverse" : " / forward");
            if (unloading) status="Tipping bucket";
            else if (tick>=1150 && tick<1600) status="Raising boom";
            else if (tick>=2250 && tick<2650) status="Lowering boom";
            float stopError = Vector2.Distance(new Vector2(p.x,p.z),new Vector2(r[0],r[1]));
            if (i>0 && i%50==0) maxStopError=Mathf.Max(maxStopError,stopError);
            if (i==200) {
                bool ok=contacts==0 && total/200<.20f && maxStopError<.25f && raised && tipped
                    && Vehicle.Lift<.12f && Cargo.childCount==8 && minRetained==Cargo.childCount;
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
            if (Vehicle) Vehicle.Hold();
            trace?.Dispose();
            solver?.Dispose();
            if (ok) Debug.Log("Shantui "+Mode+" "+message); else Debug.LogError("Shantui "+Mode+" "+message);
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
                $"Shantui    /    {Mode}-MPC    /    {Mathf.Max(0,tick)*Dt:F1} s    /    {distance:F3} m\n{status}\nWhite   Reference      Cyan   Rear axle");
        }
    }
}
