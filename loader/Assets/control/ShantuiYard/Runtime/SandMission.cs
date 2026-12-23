using System;
using System.IO;
using AGXUnity;
using AGXUnity.Model;
using LoaderLpv;
using UnityEngine;

namespace ShantuiYard
{
    [DisallowMultipleComponent]
    public sealed class SandMission:MonoBehaviour
    {
        public enum TrackingMode { Straight, LPV }
        public enum FillMode { ForceFeedback, Fixed }
        public TrackingMode Tracking;
        public FillMode Filling;
        public ShantuiElectricDrive Drive;
        public DeformableTerrain Sand;
        public TerrainCollider Surface;
        public DeformableTerrainShovel Shovel;
        public Vector3 LipBottom;
        public ContactMaterial[] Contacts;
        [Range(1,3)] public int Cycles=3;
        public bool Done {get;private set;}
        public bool Success {get;private set;}
        public ScoopController Controller {get;private set;}
        ISandSensor sensor;
        IFillLaw fill;
        ITravelTracker tracker;
        ILanePlanner planner;
        SandLog report;

        // Optional overrides. Invoke before Start; the mission owns the tracker's lifetime.
        public void Configure(ISandSensor perception=null, ILanePlanner planning=null,
                              ITravelTracker tracking=null, IFillLaw filling=null)
        {
            if(Controller!=null) throw new InvalidOperationException("Configure before Start");
            sensor=perception; planner=planning; tracker=tracking; fill=filling;
        }
        Simulation sim;
        Matrix4x4 bucketToCad;
        int tick;
        string result="";

        void Awake()
        {
            bucketToCad=Drive.transform.worldToLocalMatrix*Shovel.transform.localToWorldMatrix;
            foreach(var c in Contacts) ContactMaterialManager.Instance.Add(c);
        }

        void Start()
        {
            try {
                sim=Simulation.Instance.GetInitialized<Simulation>();
                if(Application.isBatchMode) agx.agxSWIG.setNumThreads(1);
                Time.fixedDeltaTime=sim.TimeStep=ScoopController.Dt;
                Drive.Initialize();
                Sand.GetInitialized<DeformableTerrain>();
                Shovel.GetInitialized<DeformableTerrainShovel>();
                if(Sand.Native==null||Shovel.Native==null||!Surface)
                    throw new InvalidOperationException("Missing terrain, cutting edge or range target.");
                if(Application.isBatchMode && int.TryParse(Environment.GetEnvironmentVariable("SHANTUI_CYCLES"),out int count))
                    Cycles=Mathf.Clamp(count,1,3);
                if(Application.isBatchMode) {
                    if(Enum.TryParse(Environment.GetEnvironmentVariable("SHANTUI_TRACKING"),true,out TrackingMode mode)) Tracking=mode;
                    if(Enum.TryParse(Environment.GetEnvironmentVariable("SHANTUI_FILL"),true,out FillMode law)) Filling=law;
                }
                sensor??=new ProfileScanner(Drive,Shovel,Surface,LipBottom);
                planner??=new StraightLane();
                tracker??=Tracking==TrackingMode.LPV ? (ITravelTracker)new LpvTracker() : new StraightTracker();
                fill??=Filling==FillMode.Fixed ? (IFillLaw)new FixedFeed() : new Admittance();
                Controller=new ScoopController(Cycles,fill,planner,tracker);
                string path=Environment.GetEnvironmentVariable("SHANTUI_OUTPUT")??
                    Path.GetFullPath("Library/ShantuiYard/scoop");
                report=new SandLog(path,bucketToCad,sensor,planner,tracker,fill);
                sim.StepCallbacks.PreStepForward+=Step;
            } catch(System.Exception ex) {Fail(ex);}
        }

        void Step()
        {
            if(Done) return;
            try {
                var c=Controller;
                var from=c.Phase;
                var m=sensor.Read(c.Phase==Stage.Scan);
                c.Step(m);
                if(c.Phase!=from) Debug.Log($"Sand #{c.Cycle} {c.Elapsed:F2}s {from} -> {c.Phase} range={c.ScanDistance:F2} estimate={c.EstimatedKg:F0} kg");
                report.Record(tick++,this,from,m);
                if(c.Finished) {
                    Drive.Hold();
                    Success=report.Finish(c,Cycles);
                    result=Success?"Verified":report.Failure;
                    Done=true;
                    Debug.Log("Shantui sand trial "+result);
                } else Drive.Drive(c.SpeedCommand,c.SteeringCommand,c.LiftCommand,c.CurlCommand,ScoopController.Dt);
            } catch(System.Exception ex) {Fail(ex);}
        }

        void Fail(System.Exception ex)
        {
            Done=true;
            Success=false;
            result=ex.Message;
            Debug.LogException(ex);
            Drive?.Hold();
            report?.Dispose();
        }

        void OnGUI()
        {
            var c=Controller;
            if(c==null) return;
            GUI.Box(new Rect(14,14,315,113),"SHANTUI     /     S02   DRY SAND");
            GUI.Label(new Rect(26,41,290,80),
                $"Scoop {c.Cycle}/{Cycles}     {c.Phase}     {c.Elapsed:F1} s\n"+
                $"Lift {c.ForceN*.001f:F1} kN     Slip {c.Slip:P0}     Cut {c.Advance:F2} m\n"+
                $"Payload {c.EstimatedKg:F0} kg    {result}");
        }
        void OnDisable()
        {
            if(sim) sim.StepCallbacks.PreStepForward-=Step;
            if(!Done && Controller!=null) {
                Controller.Stop("Mission disabled");
                if(Drive && Drive.Ready && Drive.Waist && Drive.Waist.Native!=null) Drive.Hold();
                Done=true;
            }
            tracker?.Dispose();
            tracker=null;
            report?.Dispose();
        }
    }
}
