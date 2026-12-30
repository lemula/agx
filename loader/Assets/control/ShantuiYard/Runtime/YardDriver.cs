using System;
using System.IO;
using System.Diagnostics;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Utils;
using GUI=UnityEngine.GUI;
using LoaderLpv;
using UnityEngine;
using Debug=UnityEngine.Debug;

namespace ShantuiYard
{
    // The simulator is a driver, not a second controller. Each step waits for its own ROS reply.
    public sealed class YardDriver : MonoBehaviour
    {
        public ShantuiElectricDrive Drive;
        public DeformableTerrain Terrain;
        public DeformableTerrainShovel Shovel;
        public TerrainCollider Surface;
        public ContactMaterial[] Contacts;
        public Vector3 Heel;
        public Transform Bay;
        public HopperScale Hopper;
        public IndoorRig Rig;
        DispatchPanel panel;
        string activeSource;
        int rockVisits;
        public DualYard Dual {get; private set;}
        public int Cycle => last?.cycle ?? 1;
        public bool Rock => Dual && activeSource=="S01";
        public HopperScale Receiver => Rock ? Dual.RockHopper : Hopper;
        public string ReceiverId => Rock ? "H04" : "H03";
        const string Extra=",est_x,est_y,est_yaw,est_speed,match_m,inliers,scan_tick,cloud_tick,image_tick,marker,toe_m,face_m,center_m,clearance_m,depth_m"+
            ",obs_x,obs_y,obs_vx,obs_vy,obs_r,detour,replans,waiting,truth_x,truth_y,moving"+
            ",agx_active,agx_x,agx_y,traffic_hits,probe_contacts,probe_peak_n,probe_vx,sensor_seed";
        public bool Detouring => last?.detour==true;
        public bool EmergencyStop;
        public bool FollowCamera=true;
        Vector3 overview;
        Quaternion view;
        Camera observer;
        uint threads;
        public bool Done {get;private set;}
        public bool Success {get;private set;}
        public bool ParkedFull {get;private set;}
        public string Stage => last?.stage;
        public int Tick {get;private set;}
        public string Output {get;private set;}
        public int Hits {get;private set;}
        ProfileScanner sensors;
        Simulation sim;
        Process worker;
        StreamWriter csv, execution, contactAudit, driveAudit;
        bool returnV3Receipt;
        Reply last;
        string result="";
        const float Dt=.01f;
        [Serializable] sealed class State {
            public int tick;
            public float x,y,yaw,gamma,speed,wheel_speed,lift,curl,split,left_n,right_n,curl_n,
                         lip_height,heel_height,reach,hopper_kg,free_height;
            public string hopper_id="H03";
            public float[] scan;
            public bool stop,enabled=true,clear=true,valid=true;
        }
#pragma warning disable CS0649
        [Serializable] sealed class Reply {
            public int tick,cycle,delivered,solves;
            public float speed,rate,lift,curl,estimate,hopper_gain,slip,advance,error,ref_x,ref_y;
            public string stage,reason;
            public string skill_source,skill_status,capacity_hopper;
            public string FullReceiver(string fallback) =>
                capacity_hopper=="H03" || capacity_hopper=="H04" ? capacity_hopper : fallback;
            public int skill_revision;
            public float est_x,est_y,est_yaw,est_speed,match_m,toe_m,toe_x,toe_y,face_m,center_m,clearance_m,depth_m;
            public int inliers,scan_tick,cloud_tick,image_tick,marker;
            public int replans,face_tick;
            public float entry_x,entry_y,entry_yaw,entry_curl,face_slope;
            public bool capacity_stop;
            public string Entry(int count) => FormattableString.Invariant($",{entry_x:F5},{entry_y:F5},{entry_yaw:F7},{entry_curl:F7},{face_slope:F6},{face_tick},{(capacity_stop?1:0)},{count}");
            public float obs_x,obs_y,obs_vx,obs_vy,obs_r;
            public bool detour,waiting;
            public string Avoidance() => FormattableString.Invariant($",{obs_x:F4},{obs_y:F4},{obs_vx:F4},{obs_vy:F4},{obs_r:F4},{(detour ? 1 : 0)},{replans},{(waiting ? 1 : 0)}");
            public string Log() => FormattableString.Invariant($",{est_x:F5},{est_y:F5},{est_yaw:F6},{est_speed:F4},{match_m:F6},{inliers},{scan_tick},{cloud_tick},{image_tick},{marker},{toe_m:F4},{face_m:F4},{center_m:F4},{clearance_m:F4},{depth_m:F4}");
            public bool done,hold,success,request_scan;
        }
#pragma warning restore CS0649
        void Awake() {
            foreach(var pair in Contacts) ContactMaterialManager.Instance.Add(pair);
        }

        void Start() {
            try {
                Dual=GetComponent<DualYard>();
                panel=GetComponent<DispatchPanel>();
                if (Dual && (!panel || panel.Approved==null))
                    throw new InvalidOperationException("No approved dispatch");
                if(Dual) {
                    activeSource=panel.Current(1).source;
                    rockVisits=Rock ? 1 : 0;
                }
                sim=Simulation.Instance.GetInitialized<Simulation>();
                threads=agx.agxSWIG.getNumThreads();
                agx.agxSWIG.setNumThreads(1);
                observer=Camera.main;
                if(observer) {overview=observer.transform.position;view=observer.transform.rotation;}
                Time.fixedDeltaTime=sim.TimeStep=Dt;
                Drive.Initialize();
                Terrain.GetInitialized<DeformableTerrain>();
                Shovel.GetInitialized<DeformableTerrainShovel>();
                sensors=new ProfileScanner(Drive,Shovel,Surface,Heel);
                if(Rig) Rig.Begin(this);
                string trial="haul";
                if(Rig) trial=Rig.CrossTraffic?(Rig.ReturnTraffic?"avoidance":"avoidance_single"):"indoor";
                if(Dual) trial="dispatch_run";
                Output=Path.GetFullPath(Environment.GetEnvironmentVariable("YARD_OUTPUT")??"Library/ShantuiYard/"+trial);
                Directory.CreateDirectory(Path.GetDirectoryName(Output));
                if (Rig && Environment.GetEnvironmentVariable("YARD_V3_RECORD")=="1") {
                    if (File.Exists(Output+".csv") || File.Exists(Output+".obs.jsonl"))
                        throw new IOException("Choose a fresh YARD_OUTPUT for V3");
                    execution=new StreamWriter(new FileStream(Output+".exec.csv",FileMode.CreateNew,FileAccess.Write));
                    execution.WriteLine("tick,cycle,stage,accepted,speed_cmd,rate_cmd,lift_cmd,curl_cmd,speed,wheel_speed,lift,curl,gamma,split,left_n,right_n,curl_n,lip_x,lip_y,lip_z,hits,traffic_hits,emergency");
                    bool pilot=Application.isBatchMode && Dual && Environment.GetEnvironmentVariable("YARD_V3_PILOT")=="1";
                    returnV3Receipt=pilot && !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_NOMINAL"));
                    if (returnV3Receipt && !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_TRAVEL"))) {
                        driveAudit=new StreamWriter(new FileStream(Output+".drive.csv",FileMode.CreateNew,FileAccess.Write));
                        driveAudit.WriteLine("tick,velocity,rate,previous,desired,target,steer_limits,left_limits,right_limits,curl_limits");
                    }
                    if (pilot && Environment.GetEnvironmentVariable("YARD_V3_CONTACT")=="1") {
                        contactAudit=new StreamWriter(new FileStream(Output+".contact.csv",FileMode.CreateNew,FileAccess.Write));
                        contactAudit.WriteLine("tick,force_x,force_y,force_z,contact_n,separation_n,deformation_n,inner_kg,total_kg,penetration_valid,penetration_n");
                    }
                }
                csv=new StreamWriter(Output+".csv"){ AutoFlush=true };
                csv.WriteLine("tick,cycle,stage,x,y,yaw,gamma,speed,cmd,rate,lift,curl,lip_x,lip_y,lip_z,heel_y,left_n,right_n,slip,advance,estimate_kg,bucket_kg,scale_kg,raw_kg,inside_kg,free_m,delta_kg,delivered,solves,error_m,ref_x,ref_y,hits,split,carried_kg"+(Rig?Extra:"")+
                    (Dual?",source,receiver,h03_kg,h04_kg,h03_inside,h04_inside,toe_x,toe_y,start_x,start_y,start_yaw,park_x,park_y,park_yaw,entry_x,entry_y,entry_yaw,entry_curl,face_slope,face_tick,capacity_stop,requested,curl_n,wheel_speed,capacity_id":""));
                var p=new ProcessStartInfo("/bin/bash",Dual?"sim.sh dispatch":Rig?"sim.sh indoor":"sim.sh"){
                    WorkingDirectory=Path.Combine(Application.dataPath,"control/ShantuiYard/ROS2"),
                    UseShellExecute=false,RedirectStandardInput=true,RedirectStandardOutput=true,
                    RedirectStandardError=true,CreateNoWindow=true};
                foreach(string k in new[]{"PYTHONPATH","PYTHONHOME","LD_LIBRARY_PATH","LD_PRELOAD","ROS_DISTRO","AMENT_PREFIX_PATH"})
                    p.EnvironmentVariables.Remove(k);
                if(Rig) {
                    // Physical assignment and shape are audit-only, even in a paired trial.
                    // The optional empty-aisle controller runs only in a dedicated editor test.
                    // Keep the scene, material and mass flags out of the observation process.
                    if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_SHORT")) &&
                        (!Application.isEditor || !Application.isBatchMode || !returnV3Receipt ||
                         Rig.CrossTraffic || Environment.GetEnvironmentVariable("YARD_V3_SCENE") != "empty" ||
                         Environment.GetEnvironmentVariable("YARD_V3_EMPTY") != "short" ||
                         !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_BALLAST_KG"))))
                        throw new InvalidOperationException("V3 short leg requires the isolated empty test");
                    if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_TRAVEL")) ||
                        !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_RL"))) {
                        string scene=Environment.GetEnvironmentVariable("YARD_V3_SCENE");
                        string course=Environment.GetEnvironmentVariable("YARD_V3_TRAVEL");
                        bool haul=course=="haul" || course=="circuit";
                        if (!Application.isEditor || !Application.isBatchMode || !returnV3Receipt ||
                            Rig.CrossTraffic || panel.Agent!="off" ||
                            !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YARD_V3_BALLAST_KG")) ||
                            (haul ? scene!="standard" && scene!="cross" :
                             scene!="empty" || Environment.GetEnvironmentVariable("YARD_V3_EMPTY")!="travel"))
                            throw new InvalidOperationException("V3 travel requires the isolated batch fixture");
                    }
                    p.EnvironmentVariables.Remove("YARD_V3_SCENE");
                    p.EnvironmentVariables.Remove("YARD_V3_HEIGHT");
                    p.EnvironmentVariables.Remove("YARD_V3_BALLAST_KG");
                    p.EnvironmentVariables["YARD_LOCALIZER"]=Rig.Backend;
                    p.EnvironmentVariables["YARD_OUTPUT"]=Output;
                }
                if(Dual) {
                    p.EnvironmentVariables["YARD_START_POSE"]=panel.StartPose;
                    p.EnvironmentVariables["YARD_AGENT"]=panel.Agent;
                    if(panel.Agent=="codex") DispatchPanel.ConfigurePath(p);
                    File.WriteAllText(Output+".plan.json",panel.Approved);
                }
                worker=new Process{StartInfo=p};
                worker.ErrorDataReceived+=(sender,e)=>{if(!string.IsNullOrWhiteSpace(e.Data)) Debug.LogWarning("Yard ROS "+e.Data);};
                worker.Start();
                worker.BeginErrorReadLine();
                if(Dual) {
                    worker.StandardInput.WriteLine(Convert.ToBase64String(System.Text.Encoding.UTF8.GetBytes(panel.Approved)));
                    worker.StandardInput.Flush();
                }
                if(Read(90000)!="ready") throw new IOException("ROS setup failed");
                sim.ContactCallbacks.OnContact(Contact);
                sim.StepCallbacks.PreStepForward+=Step;
            } catch(System.Exception e) { Fail(e); }
        }

        bool Contact(ref ContactData contact) {
            if(Done || !contact.Component1 || !contact.Component2) return false;
            var a=contact.Component1.transform;
            var b=contact.Component2.transform;
            if(b.IsChildOf(Drive.transform)) (a,b)=(b,a);
            if(a.IsChildOf(Drive.transform) && (b.IsChildOf(Hopper.transform)||b.IsChildOf(Bay)||(Dual && b.IsChildOf(Dual.RockHopper.transform)))) {
                if(Hits++==0) Debug.LogError("Yard collision "+a.name+" / "+b.name);
            }
            return false;
        }

        string Read(int ms) {
            var line=worker.StandardOutput.ReadLineAsync();
            if(!line.Wait(ms)) throw new TimeoutException("Yard ROS command expired");
            return line.Result??throw new IOException("Yard ROS exited");
        }

        // Independent load audit. At the stationary weighing poses only, include
        // the heaped cap above the lip, outside AGX's inner-volume measurement.
        float Carried(Vector3 lip) {
            var grains=Terrain.GetParticles();
            var forward=Vector3.ProjectOnPlane(Drive.Front.forward,Vector3.up).normalized;
            var side=Vector3.Cross(Vector3.up,forward);
            double sum=0;
            uint count=(uint)grains.size();
            for(uint i=0;i<count;i++) {
                var grain=grains.at(i);
                var r=grain.getPosition().ToHandedVector3()-lip;
                float along=Vector3.Dot(r,forward);
                if(along< -1.65f || along>.30f || Mathf.Abs(Vector3.Dot(side,r))>1.28f ||
                    r.y<-.64f || r.y>1.15f) continue;
                sum+=grain.getMass();
            }
            return (float)sum;
        }

        // Accept a new receiver only at Start, after completing the previous
        // delivery. Keep the operator-approved preview immutable for auditing.
        void CheckDispatch(Reply c) {
            if(c.done && c.hold && c.stage=="Fault") return;
            if(c.cycle<Cycle || c.cycle>Cycle+1 || c.cycle>panel.Count)
                throw new IOException("Invalid dispatch sequence");
            string expected=panel.Current(c.cycle).source;
            string source=panel.Agent=="off" ? expected : c.skill_source;
            if((source!="S01" && source!="S02") || (!panel.Flexible && source!=expected))
                throw new IOException("Unapproved dispatch station");
            if(c.stage=="Review" && (c.speed!=0 || c.rate!=0 || c.hold || c.done))
                throw new IOException("Invalid dispatch review command");
            if(c.cycle==Cycle) {
                if(source!=activeSource) throw new IOException("Station changed within a load");
                return;
            }
            if(c.done || c.stage!="Start" || c.delivered!=Cycle || Stage!="EnterBay")
                throw new IOException("Invalid dispatch handoff");
            int count=rockVisits+(source=="S01" ? 1 : 0);
            if(count>panel.RockCount || c.cycle-count>panel.Count-panel.RockCount)
                throw new IOException("Material quota exceeded");
            rockVisits=count;
            activeSource=source;
        }

        void Step() {
            if(Done) return;
            try {
                Hopper.Sample(Terrain,Tick);
                if(Dual) Dual.RockHopper.Sample(Terrain,Tick);
                var scale=Receiver;
                string receiver=ReceiverId;
                var m=sensors.Read(false);
                var rear=Drive.Rear;
                var edge=Shovel.CuttingEdge.Center;
                var s=new State {
                    tick=Tick, x=rear.position.x,y=rear.position.z,yaw=Mathf.Atan2(rear.forward.z,rear.forward.x),
                    gamma=m.Angle,speed=m.Speed,wheel_speed=m.WheelSpeed,lift=m.Lift,curl=m.Curl,split=m.LiftSplit,
                    left_n=m.LeftN,right_n=m.RightN,curl_n=m.CurlN,lip_height=m.LipHeight,heel_height=m.HeelHeight,
                    reach=m.LipReach,hopper_kg=scale.Kg,free_height=scale.FreeHeight,stop=EmergencyStop,clear=Hits==0,
                    valid=Tick<80||scale.Ready,
                    scan=!Rig && last?.request_scan==true ? ProfileScanner.Ranges(Surface,Drive.Front,edge) : new[]{-1f,-1f,-1f,-1f,-1f}
                };
                // The old scene retains its direct feedback for regression. Indoor truth stays in the audit CSV.
                var packet=Rig ? Rig.Observe(this,m,Stage) : JsonUtility.ToJson(s);
                if (contactAudit!=null) AuditContact();
                // A step reaches this point only if the preceding Drive call
                // succeeded. Never return the native force measurements to ROS.
                if (returnV3Receipt && last!=null) {
                    var ack=FormattableString.Invariant($"{last.tick},{last.speed:R},{last.rate:R},{last.lift:R},{last.curl:R}");
                    packet=packet.Substring(0,packet.Length-1)+",\"v3_ack\":["+ack+"]}";
                }
                worker.StandardInput.WriteLine(packet);
                worker.StandardInput.Flush();
                var c=JsonUtility.FromJson<Reply>(Read(Rig?4500:1000));
                if(c==null || c.tick!=Tick || string.IsNullOrEmpty(c.stage) ||
                    !(Mathf.Abs(c.speed)<=2 && Mathf.Abs(c.rate)<=.30f && c.lift>=-.05f && c.lift<=.52f &&
                      c.curl>=-.15f && c.curl<=.115f)) throw new IOException("Invalid yard command");
                int priorTag=last?.marker??-1;
                float priorToe=last?.toe_m??0, priorFace=last?.face_m??0;
                bool newRoute=last!=null && (c.replans!=last.replans || c.detour!=last.detour || c.waiting!=last.waiting);
                bool change=c.stage!=last?.stage || newRoute;
                if(Rig && newRoute)
                    Debug.Log(FormattableString.Invariant($"Traffic {Tick*.01:F2}s detour={c.detour} wait={c.waiting} branches={c.replans} track=({c.obs_x:F2},{c.obs_y:F2}) v=({c.obs_vx:F2},{c.obs_vy:F2})"));
                if(Dual) {
                    CheckDispatch(c);
                    // Both scales are fresh even on the Start handoff tick.
                    // The next observation will also switch the depth camera.
                    scale=Receiver;
                    receiver=ReceiverId;
                    if(panel.Agent!="off" && (last?.skill_status!=c.skill_status || last?.skill_revision!=c.skill_revision))
                        Debug.Log($"Yard agent {panel.Agent} tick={Tick} rev={c.skill_revision} {activeSource} {c.skill_status}");
                }
                last=c;
                float bucket=(float)Shovel.Native.getInnerSoilMass();
                if(change) Debug.Log(FormattableString.Invariant($"Haul {Tick*.01:F2}s #{c.cycle} {c.stage} ({s.x:F2},{s.y:F2},{s.yaw:F3}) bucket={bucket:F1} {receiver}={scale.Kg:F1} grains={scale.InsideKg:F1} {c.reason}"));
                // Retain every actuator and tyre sample during contact for the independent audit.
                bool digging=Dual && (c.stage=="Probe" || c.stage=="Cut" || c.stage=="Fill" || c.stage=="Breakout");
                if(digging || Tick%5==0 || change || (Rig && (c.marker!=priorTag || c.toe_m!=priorToe || c.face_m!=priorFace))) {
                    float carried=(c.stage=="Weigh"||c.stage=="Verify")?Carried(edge):-1;
                    csv.WriteLine(FormattableString.Invariant($"{Tick},{c.cycle},{c.stage},{s.x:F5},{s.y:F5},{s.yaw:F5},{s.gamma:F5},{m.Speed:F4},{c.speed:F4},{c.rate:F4},{m.Lift:F5},{m.Curl:F5},{edge.x:F4},{edge.y:F4},{edge.z:F4},{m.HeelHeight:F4},{m.LeftN:F1},{m.RightN:F1},{c.slip:F4},{c.advance:F4},{c.estimate:F2},{bucket:F2},{scale.Kg:F2},{scale.RawKg:F2},{scale.InsideKg:F2},{scale.FreeHeight:F4},{c.hopper_gain:F2},{c.delivered},{c.solves},{c.error:F5},{c.ref_x:F4},{c.ref_y:F4},{Hits},{m.LiftSplit:F6},{carried:F2}")+(Rig?c.Log()+c.Avoidance()+Rig.AuditTraffic():"")+
                        (Dual ? FormattableString.Invariant($",{activeSource},{receiver},{Hopper.Kg:F3},{Dual.RockHopper.Kg:F3},{Hopper.InsideKg:F3},{Dual.RockHopper.InsideKg:F3},{c.toe_x:F3},{c.toe_y:F3},{panel.StartPose},-10,-12.8,0")+c.Entry(panel.Count)+FormattableString.Invariant($",{m.CurlN:F1},{m.WheelSpeed:F5},{(c.capacity_stop ? (c.FullReceiver(receiver)=="H03" ? 3 : 4) : 0)}") : ""));
                }
                bool collision=Hits>0 || (Rig && Rig.TrafficHits>0);
                bool stop=c.hold || c.done || collision || EmergencyStop;
                if(stop) {
                    Drive.Hold();
                    Success=c.success && c.delivered==(Dual?panel.Count:3) && !collision && !EmergencyStop;
                    ParkedFull=Dual && c.done && c.hold && c.capacity_stop && c.stage=="Full" &&
                        c.delivered<panel.Count && !collision && !EmergencyStop;
                    result=Success?"Complete":ParkedFull?$"{c.FullReceiver(receiver)} full. Parked after {c.delivered}/{panel.Count}.":collision?"AGX collision":c.reason;
                    Done=true;
                    csv.Dispose();
                } else Drive.Drive(c.speed,c.rate,c.lift,c.curl,Dt);
                // Independent 100 Hz audit: pre-step measurements and the four setpoints
                // accepted by Drive. A terminal Hold is never an imitation target.
                if (execution!=null) {
                    string targets=stop ? ",,," : FormattableString.Invariant($"{c.speed:R},{c.rate:R},{c.lift:R},{c.curl:R}");
                    execution.WriteLine(FormattableString.Invariant($"{Tick},{c.cycle},{c.stage},{(stop?0:1)},{targets},{m.Speed:R},{m.WheelSpeed:R},{m.Lift:R},{m.Curl:R},{m.Angle:R},{m.LiftSplit:R},{m.LeftN:R},{m.RightN:R},{m.CurlN:R},{edge.x:R},{edge.y:R},{edge.z:R},{Hits},{(Rig?Rig.TrafficHits:0)},{(EmergencyStop?1:0)}"));
                    if (stop) {
                        execution.Dispose();
                        contactAudit?.Dispose();
                    }
                }
                if (driveAudit!=null) {
                    if (stop) driveAudit.Dispose();
                    else driveAudit.WriteLine(FormattableString.Invariant($"{Tick},{Drive.WheelTarget:R},{Drive.AppliedRate:R},{Drive.PreviousTarget:R},{Drive.BoundedTarget:R},{Drive.AngleTarget:R},{Drive.Steering.LastLimits},{Drive.LeftLift.LastLimits},{Drive.RightLift.LastLimits},{Drive.Bucket.LastLimits}"));
                }
                Tick++;
            } catch(System.Exception e) {Fail(e);}
        }

        void Fail(System.Exception e) {
            Done=true;
            Success=false;
            result=e.Message;
            Drive?.Hold();
            csv?.Dispose();
            execution?.Dispose();
            contactAudit?.Dispose();
            driveAudit?.Dispose();
            Debug.LogException(e);
        }
        void AuditContact() {
            var shovel=Shovel.Native;
            var total=shovel.getContactForce();
            var separation=shovel.getSeparationContactForce();
            var deformation=shovel.getDeformationContactForce();
            var f=total.ToHandedVector3();
            float s=separation.ToHandedVector3().magnitude, d=deformation.ToHandedVector3().magnitude;
            var penetration=new agx.Vec3();
            var torque=new agx.Vec3();
            bool valid=shovel.getPenetrationForce(ref penetration,ref torque);
            float value=valid ? penetration.ToHandedVector3().magnitude : 0f;
            contactAudit.WriteLine(FormattableString.Invariant($"{Tick},{f.x:R},{f.y:R},{f.z:R},{f.magnitude:R},{s:R},{d:R},{shovel.getInnerSoilMass():R},{shovel.getTotalSoilMass():R},{(valid?1:0)},{value:R}"));
        }

        public void Frame() {
            if(!observer) return;
            if(!FollowCamera) {
                observer.transform.SetPositionAndRotation(overview,view);
                return;
            }
            var f=Vector3.ProjectOnPlane(Drive.Rear.forward,Vector3.up).normalized;
            if(Dual && Drive.Rear.position.z > -6.2f && f.z>.9f) {
                // Keep the chase camera inside the current bay to avoid the
                // dividing walls and overhead sign obscuring the bucket.
                float offset=Drive.Rear.position.x+(Rock?12.3f:0);
                observer.transform.position=Drive.Rear.position+Vector3.right*(offset>1?-4.9f:4.9f)
                    +Vector3.up*3.65f-f*1.5f;
                observer.transform.LookAt(Drive.Rear.position+f*3.1f+Vector3.up*.65f);
                return;
            }
            var target=Drive.Rear.position+f*2.65f+Vector3.up*.96f;
            observer.transform.position=target+Vector3.Cross(Vector3.up,f)*9.5f+Vector3.up*5.2f+f*2.25f;
            observer.transform.LookAt(target);
        }

        void LateUpdate() => Frame();

        void OnGUI() {
            if(last==null) {
                if(Done) GUI.Box(new Rect(16,16,620,70),"Dispatch failed before arming. Check pose and ROS console.\n"+result);
                return;
            }
            if(Rig && Rig.Preview) {
                float w=Mathf.Min(330,Screen.width*.32f);
                GUI.DrawTexture(new Rect(Screen.width-w-16,16,w,w/1.5f),Rig.Preview);
                GUI.Box(new Rect(Screen.width-w-16,16+w/1.5f,w,55),
                    $"LiDAR  {last.inliers}  /  {last.match_m*1000:F1} mm   Tag  {last.marker}\nX  {last.est_x:F2}   Z  {last.est_y:F2}   Free  {last.depth_m:F2} m");
                if(Done && !Success) GUI.Box(new Rect(16,180,600,40),result);
                else if(Rig.CrossTraffic) GUI.Box(new Rect(16,180,325,54),
                    $"{(last.waiting ? "YIELD" : last.detour ? "DETOUR" : "GLOBAL")}    Replans {last.replans}\n"+
                    (last.obs_r>0 ? $"Track ({last.obs_x:F1}, {last.obs_y:F1}) m    V ({last.obs_vx:F2}, {last.obs_vy:F2})" : "No aisle track"));
            }
            if(Dual) {
                string toe=last.face_tick>0 ? $"({last.entry_x:F2}, {last.entry_y:F2})   {last.entry_yaw*Mathf.Rad2Deg:F2}°" : "scan pending";
                GUI.Box(new Rect(16,240,325,62),
                    $"H03   {Hopper.Kg:F0} kg      H04   {Dual.RockHopper.Kg:F0} kg\nLiDAR X/Z   {toe}");
                if(panel.Agent!="off")
                    GUI.Box(new Rect(16,!Done && last.capacity_stop ? 346 : 308,325,48),
                        $"Agent  {panel.Agent}     Schedule changes  {last.skill_revision}\n{last.skill_status}");
            }
            if(GUI.Button(new Rect(16,142,154,32),FollowCamera?"View yard":"Follow vehicle")) FollowCamera=!FollowCamera;
            if(!Done && last.capacity_stop) GUI.Box(new Rect(16,308,325,32),$"{last.FullReceiver(ReceiverId)} full. Returning to parking.");
            if(!Done && GUI.Button(new Rect(174,142,167,32),"STOP")) EmergencyStop=true;
            GUI.Box(new Rect(16,16,325,122),Dual ? $"{activeSource}   /   {ReceiverId}      SHANTUI     •     ROS 2" : "S02   /   H03      SHANTUI     •     ROS 2");
            GUI.Label(new Rect(30,45,300,90),
                $"Pass {last.cycle}/{(Dual?panel.Count:3)}    {last.stage}      {Tick*.01:F1} s\n"+
                $"Payload {last.estimate:F0} kg     {ReceiverId} {Receiver.Kg:F0} kg\n"+
                $"LPV-MPC {last.solves}    Delivered {last.delivered}\n{result}");
        }
        void OnDisable() {
            if(sim) {
                sim.StepCallbacks.PreStepForward-=Step;
                sim.ContactCallbacks.Remove(Contact);
            }
            if(threads>0) agx.agxSWIG.setNumThreads(threads);
            if(Drive && Drive.Ready && Drive.Waist && Drive.Waist.Native!=null) Drive.Hold();
            csv?.Dispose();
            execution?.Dispose();
            contactAudit?.Dispose();
            driveAudit?.Dispose();
            if(worker!=null) {
                try {
                    if(!worker.HasExited) {
                        worker.StandardInput.Close();
                        if(!worker.WaitForExit(1000)) worker.Kill();
                    }
                } finally {worker.Dispose();}
            }
        }
    }
}
