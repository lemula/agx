using System;
using System.IO;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEngine;
using Process = System.Diagnostics.Process;

namespace DL300Koopman
{
    public sealed class KoopmanCycle : MonoBehaviour
    {
        public enum Predictor { Analytic, Deep }
        public Predictor Mode = Predictor.Deep;
        public WheelLoader Loader;
        public LineRenderer Reference;
        public Transform Truck, Pile;
        public bool Done { get; private set; }
        public bool Passed { get; private set; }
        [Serializable] class Measurement { public float[] state; }
        [Serializable] class Reply {
            public int phase=0, gear=0;
            public float effort=float.NaN, rate=float.NaN;
            public bool done=false, braking=false;
            public float[] path=null;
        }
        [Serializable] class Sample
        {
            public float t;
            public float[] state;
            public Reply command;
        }

        StreamWriter trace;
        Simulation sim;
        Dl300Drive drive;
        Process worker;
        Reply command;
        int tick=-100, stageTicks;
        bool collision;
        string status="Settling";
        const float Dt=Dl300Drive.PhysicsStep;
        const int Period=Dl300Drive.SampleTicks;

        void Start()
        {
            try {
                sim=Simulation.Instance.GetInitialized<Simulation>();
                Time.fixedDeltaTime=sim.TimeStep=Dt;
                drive=new Dl300Drive(Loader);
                drive.Apply(0,-.5f,0);
                StartWorker();
                var traceFile=Application.isBatchMode ? Environment.GetEnvironmentVariable("KOOPMAN_TRACE") : null;
                if (!string.IsNullOrEmpty(traceFile))
                    trace=new StreamWriter(new FileStream(traceFile,FileMode.CreateNew,FileAccess.Write));
                sim.ContactCallbacks.OnContact(OnContact);
                sim.StepCallbacks.PreStepForward+=Step;
            } catch (System.Exception e) { Finish(false,e.Message); }
        }

        void StartWorker()
        {
            string root=Path.Combine(Application.dataPath,"control/kooman_mpc");
            string python=Environment.GetEnvironmentVariable("KOOPMAN_PYTHON") ??
                Path.GetFullPath(Path.Combine(Application.dataPath,"../Library/LpvPython/bin/python"));
            if (!File.Exists(python)) throw new FileNotFoundException("Set KOOPMAN_PYTHON",python);
            if (Mode==Predictor.Deep)
                foreach(var name in new[]{"forward.npz","reverse.npz"})
                    if(!File.Exists(Path.Combine(root,"Models",name)))
                        throw new FileNotFoundException("Deep mode requires both DL300 checkpoints. Missing "+name);
            var info=new System.Diagnostics.ProcessStartInfo(python,"-B -u worker.py "+Mode) {
                WorkingDirectory=Path.Combine(root,"Python"), UseShellExecute=false,
                RedirectStandardInput=true, RedirectStandardOutput=true, RedirectStandardError=true, CreateNoWindow=true
            };
            info.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="1";
            info.EnvironmentVariables["OMP_NUM_THREADS"]="1";
            info.EnvironmentVariables.Remove("PYTHONHOME");
            info.EnvironmentVariables.Remove("PYTHONPATH");
            worker=Process.Start(info);
            if(Read(12000)!="ready") throw new InvalidDataException("Koopman worker handshake failed");
        }

        string Read(int timeout)
        {
            var read=worker.StandardOutput.ReadLineAsync();
            if (!read.Wait(timeout)) throw new TimeoutException("Koopman worker timeout");
            return read.Result ?? throw new InvalidDataException(worker.StandardError.ReadToEnd());
        }

        bool OnContact(ref ContactData data)
        {
            if (Done || !data.Component1 || !data.Component2) return false;
            var a=data.Component1.transform;
            var b=data.Component2.transform;
            if(b.IsChildOf(Loader.transform)) (a,b)=(b,a);
            if(a.IsChildOf(Loader.transform) && (b.IsChildOf(Truck) || b.IsChildOf(Pile))) collision=true;
            return false;
        }

        void Step()
        {
            if (Done) return;
            try {
                if (collision) throw new InvalidOperationException("Contact with pile or truck");
                if (++stageTicks>3200) throw new TimeoutException("Stage timeout: "+status);
                if (tick>=0 && tick%Period==0) {
                    var x=drive.Measure();
                    if (x.Any(v=>float.IsNaN(v)||float.IsInfinity(v))) throw new InvalidDataException("Nonfinite state");
                    worker.StandardInput.WriteLine(JsonUtility.ToJson(new Measurement{state=x}));
                    worker.StandardInput.Flush();
                    var reply=JsonUtility.FromJson<Reply>(Read(4000));
                    if (reply==null || reply.phase<1 || reply.phase>3 || reply.gear!=(reply.phase==2?-1:1)
                        || !(reply.effort>=-.5f && reply.effort<=.8f && Mathf.Abs(reply.rate)<=.3f))
                        throw new InvalidDataException("Invalid MPC reply");
                    if(command==null || command.phase!=reply.phase) {
                        stageTicks=0;
                        if (Reference && reply.path!=null) {
                            Reference.positionCount=reply.path.Length/2;
                            for(int i=0;i<Reference.positionCount;i++)
                                Reference.SetPosition(i,new Vector3(reply.path[2*i],.04f,reply.path[2*i+1]));
                        }
                        Debug.Log("Koopman "+Mode+" stage "+reply.phase);
                    }
                    trace?.WriteLine(JsonUtility.ToJson(new Sample{t=tick*Dt,state=x,command=reply}));
                    command=reply;
                    status=reply.braking ? "Braking" : reply.phase==1 ? "1  Approach pile" :
                           reply.phase==2 ? "2  Reverse" : "3  Approach truck";
                    if (reply.done) { Finish(true,"Truck approach complete"); return; }
                }
                if (command!=null) drive.Apply(command.gear,command.effort,command.rate);
                tick++;
            } catch(System.Exception e) { Finish(false,e.Message); }
        }

        void Finish(bool success,string message,bool notify=true)
        {
            if (Done) return;
            Done=true;
            Passed=success;
            status=message;
            if(sim!=null) sim.StepCallbacks.PreStepForward-=Step;
            if(Loader && Loader.BrakeHinge!=null) drive?.Apply(0,-.5f,0);
            trace?.Dispose();
            trace=null;
            if(worker!=null) {
                try {
                    if (!worker.HasExited) {
                        worker.StandardInput.Close();
                        if(!worker.WaitForExit(500)) worker.Kill();
                    }
                } finally { worker.Dispose(); worker=null; }
            }
            if (!notify) return;
            if(success) Debug.Log("Koopman "+Mode+" "+status);
            else Debug.LogError("Koopman "+Mode+" "+status);
        }

        void OnDisable()
        {
            if(!Done && worker!=null) {
                Finish(false,"Stopped by operator",false);
            }
        }

        void LateUpdate()
        {
            var cam=Camera.main;
            if (cam && cam.orthographic) cam.orthographicSize=Mathf.Max(15f,18f/cam.aspect);
        }
        void OnGUI()
        {
            GUI.Box(new Rect(10,10,350,52),"DL300   /   "+Mode+"   /   "+(Mathf.Max(0,tick)*Dt).ToString("F2")+" s\n"+status);
        }
    }
}
